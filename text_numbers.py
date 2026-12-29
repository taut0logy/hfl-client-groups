"""Print the numbers in the text of Section V that the tables do not show, by subsection."""

import numpy as np
from scipy import stats

from hflgroups.evaluation import (
    AVERAGES,
    EARLIER,
    EVERYBODY,
    GROUPS,
    INTERVALS,
    NINETY,
    PARTITIONS,
    RELAY,
    STREAMS,
    TASKS,
    TUNED_GROUPS,
    TUNED_RELAY,
    accuracy,
    bill,
    break_even_times,
    compare_tuned,
    deployments,
    final_accuracy,
    geometric_mean,
    load_groups,
    on_network,
    partition_name,
    plan_results,
    planned,
    planned_cases,
    planned_costs,
    points_lost,
    points_lost_half,
    price,
    prices,
    prices_ninety,
    proposition,
    reached,
    share,
    stored_runs,
    targets,
    three_costs,
    tuned_cost,
    visits,
)
from hflgroups.network import NETWORKS, load_network, read_topology
from hflgroups.schedules import break_even_price, visits_to_target
from tables import METHODS, planner_costs, schedule_name

PLANNED_TASKS = ("fmnist", "femnist", "cifar10")


def heading(text):
    print(f"\n{text}")


def line(label, *values):
    print(f"  {label}: " + ", ".join(map(str, values)))


def span(values, digits=2):
    """Smallest and largest value."""
    return f"{np.min(values):.{digits}f} to {np.max(values):.{digits}f}"


def percent(values):
    """Range of a share, in percent."""
    return f"{100 * np.min(values):.0f} to {100 * np.max(values):.0f}%"


def interval_mean(values, transform=lambda x: x):
    """Mean with a 95% t interval, printed after `transform`."""
    values = np.asarray(values)
    half = stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
    mean, low, high = (
        transform(x) for x in (values.mean(), values.mean() - half, values.mean() + half)
    )
    return f"{mean:.2f} [{min(low, high):.2f}, {max(low, high):.2f}]"


def price_ratio():
    return price("R") / price("A_common")


def cost_of_move(phi, q=None, averages=AVERAGES):
    """Mean cost over the deployments, relative to the relay."""
    return phi * geometric_mean(bill(1, 1 / (price_ratio() if q is None else q), averages))


def partition_shares(task, interval, averages=AVERAGES, partitions=None, rate=None):
    """Cloud visits of groups relative to the relay, one value per partition."""
    return np.array(
        [
            share(visits(task, p, interval, averages, rate=rate), GROUPS, RELAY)
            for p in partitions or PARTITIONS[task]
        ]
    )


def task_visits(task, interval):
    return np.concatenate([visits(task, p, interval) for p in PARTITIONS[task]])


def setup():
    heading("A. Setup")
    q = price_ratio()
    line("nodes", *(f"{name} {len(read_topology(name)[0])}" for name in NETWORKS))
    line("price ratio q", span(q, 1), f"median {np.median(q):.1f}")
    collapsed = {"relay": [], "groups": []}
    for (task, _, seed, _, rate, _, averages, _), history in stored_runs().items():
        if task == "fmnist" and rate == 0.1 and seed >= 6:
            collapsed["groups" if averages > 1 else "relay"].append(history.max() < 0.3)
    for side, runs in collapsed.items():
        line(f"collapsed at learning rate 0.1, {side}", f"{sum(runs)} of {len(runs)} runs")


def main_result():
    heading("B. Same averages, fewer cloud visits")
    for interval in INTERVALS:
        partitions = PARTITIONS["fmnist"]
        costs = np.log([cost_of_move(phi) for phi in partition_shares("fmnist", interval)])
        lost = np.array([np.mean(points_lost("fmnist", p, interval)) for p in partitions])
        half = np.array([np.mean(points_lost_half("fmnist", p, interval)) for p in partitions])
        line(
            f"Fashion-MNIST {schedule_name(interval)}, mean and 95% interval",
            f"saving {interval_mean(costs, lambda x: 1 - np.exp(x))}",
            f"points lost {interval_mean(lost)}",
            f"half as often {interval_mean(half)}",
            f"margin to the limit {interval_mean(half / 2 - lost)}",
        )

    fractions = []
    for task, title in TASKS.items():
        for interval in INTERVALS:
            lost = [np.mean(points_lost(task, p, interval)) for p in PARTITIONS[task]]
            half = [np.mean(points_lost_half(task, p, interval)) for p in PARTITIONS[task]]
            fractions.append(np.mean(lost) / np.mean(half))
            table = task_visits(task, interval)
            same_tests = share(table, GROUPS, EVERYBODY) / AVERAGES
            more = AVERAGES * share(table, GROUPS, RELAY) - 1
            line(
                f"{title} {schedule_name(interval)}",
                f"largest loss of a partition {max(lost):.1f} points",
                f"cost if tested at the same epochs {cost_of_move(same_tests):.2f}",
                f"local epochs to the target {100 * more:+.0f}%",
            )
    line(
        "loss by moving / by averaging half as often",
        span(fractions),
        f"mean {np.mean(fractions):.2f}",
    )
    for interval in INTERVALS:
        relay = [
            final_accuracy(accuracy("cifar100", p, stream, interval))
            for p in PARTITIONS["cifar100"]
            for stream in STREAMS
        ]
        line(f"CIFAR-100, final accuracy of the relay ({interval}, 1)", f"{np.mean(relay):.1f}%")

    splits = ("dirichlet", "shards")
    for rate, seeds in ((0.01, (0, 1)), (0.1, (0, 1, 4, 5))):
        partitions = [(split, seed) for split in splits for seed in seeds]
        for interval in INTERVALS:
            lost = [points_lost("fmnist", p, interval, rate=rate) for p in partitions]
            half = [points_lost_half("fmnist", p, interval, rate=rate) for p in partitions]
            phi = partition_shares("fmnist", interval, partitions=partitions, rate=rate)
            tables = [visits("fmnist", p, interval, rate=rate) for p in partitions]
            missed = np.isinf(np.concatenate(tables)).mean(0)
            line(
                f"learning rate {rate}, {schedule_name(interval)}",
                f"points lost {np.mean(lost):.1f}",
                f"half as often {np.mean(half):.1f}",
                f"cost {span([cost_of_move(x) for x in phi])}",
                f"extra misses {100 * (missed[GROUPS] - missed[RELAY]):.0f}%",
            )

    for size, name in ((10, "ninety-ten"), (30, "ninety-thirty")):
        q = np.array([row["R"] / row["A"] for row in prices_ninety()[name]])
        costs, lost = [], []
        for interval in INTERVALS:
            for p in NINETY:
                table = visits("fmnist", p, interval, groups=name, goals="ninety")
                costs.append(cost_of_move(share(table, GROUPS, RELAY), q))
            lost.append(np.mean([points_lost("fmnist", p, interval, groups=name) for p in NINETY]))
        line(
            f"90 clients, groups of {size}",
            f"median q {np.median(q):.0f}",
            f"saving {percent(1 - np.array(costs))}",
            f"points lost {span(lost)}",
        )
        if size == 10:
            limit = 0.60 / cost_of_move(1) * cost_of_move(1, q)
            line("limit on the cost that demands the same share of visits", f"{limit:.2f}")

    doubling = []
    for averages in (2, 4, 8):
        lost, costs = [], []
        for task, partitions in EARLIER.items():
            for interval in INTERVALS:
                lost.append(np.mean([points_lost(task, p, interval, averages) for p in partitions]))
                for phi in partition_shares(task, interval, averages, partitions):
                    costs.append(cost_of_move(phi, averages=averages))
                doubling.append(np.mean([points_lost_half(task, p, interval) for p in partitions]))
        line(
            f"moving {averages - 1} of {averages} averages",
            f"points lost {span(lost)}",
            f"cost {percent(costs)}",
        )
    line("points lost by averaging half as often", span(doubling))
    routing()


def routing():
    alone, cheapest_route = [], []
    for place in deployments():
        net = load_network(place["network"], place["cloud"])
        last_leg = place["factor"] * net.to_cloud
        alone.append(last_leg.sum())
        cheapest_route.append((net.between + last_leg).min(1).sum())
    alone = np.array(alone)
    line(
        "bill relative to FedAvg, models on their cheapest route",
        f"{geometric_mean(cheapest_route / alone):.2f}",
    )
    line("the same with combined uploads (relay)", f"{geometric_mean(price('R') / alone):.3f}")
    grouped = [
        task_share(task) * geometric_mean(bill(price("R"), price("A_common")) / alone)
        for task in TASKS
    ]
    line("grouped schedules", percent(grouped))


def task_share(task):
    """Cloud visits of groups relative to the relay, mean over partitions and both schedules."""
    return geometric_mean(np.concatenate([partition_shares(task, i) for i in INTERVALS]))


def break_even():
    heading("C. From which price does it pay?")
    q = price_ratio()
    for task, title in TASKS.items():
        phi = task_share(task)
        worst = max(partition_shares(task, i).max() for i in INTERVALS)
        savings = [1 - phi * bill(1, 1 / x) for x in (2, np.median(q), 30)]
        line(
            title,
            f"phi {phi:.2f}",
            f"q* {break_even_price(phi, AVERAGES):.1f}",
            f"in the worst partition {break_even_price(worst, AVERAGES):.1f}",
            f"saving at q = 2, the median and 30 {', '.join(f'{100 * x:.0f}%' for x in savings)}",
        )
    for interval in INTERVALS:
        rows = reached(task_visits("fmnist", interval))
        late = AVERAGES * geometric_mean(rows[:, EVERYBODY] / rows[:, RELAY]) - 1
        groups = geometric_mean(rows[:, GROUPS] / rows[:, EVERYBODY]) - 1
        line(
            f"Fashion-MNIST {schedule_name(interval)}, more visits",
            f"seeing progress late {100 * late:.0f}%",
            f"averaging in groups {100 * groups:.0f}%",
        )
    line("deployments with q above 1.7 and above 2", (q > 1.7).sum(), (q > 2).sum())

    for task, title in TASKS.items():
        requests = np.concatenate([task_visits(task, i) for i in INTERVALS])
        requests = reached(requests, RELAY)
        g, r = requests[:, GROUPS], requests[:, RELAY]
        wins = [np.sum(g * (x + AVERAGES - 1) < r * x) for x in q[q > 2]]
        line(
            f"{title}, common groups, strict savings at q above 2",
            f"{min(wins)} to {max(wins)} of {len(requests)}",
            f"{np.isinf(g).sum()} group misses",
        )
    table = reached(np.concatenate([task_visits("fmnist", i) for i in INTERVALS]), RELAY)
    phi = table[:, GROUPS] / table[:, RELAY]
    needed = np.array([break_even_price(x, AVERAGES) for x in phi])
    line(
        "price ratio from which 90% of the single requests save", f"{np.quantile(needed, 0.9):.1f}"
    )

    heading("C. Group locations, site limits, public cloud prices")
    reduction = [
        1 - np.mean((price("A_planned") / price("A_common"))[on_network(n)]) for n in NETWORKS
    ]
    line(
        "planned groups lower A by",
        *(f"{n} {100 * x:.0f}%" for n, x in zip(NETWORKS, reduction, strict=True)),
    )
    for task in PLANNED_TASKS:
        for interval in INTERVALS:
            ratios = []
            for place in deployments():
                R = place["R"]
                rows = [
                    reached(case["visits"], RELAY, GROUPS) * (R, 0, bill(R, case["A"]))
                    for case in planned_cases(task, "location", [place["network"]], [interval])
                ]
                rows = np.concatenate(rows)
                ratios.append(rows[:, GROUPS] / rows[:, RELAY])
            pays = sum(geometric_mean(x) < 1 for x in ratios)
            planned_saving = 1 - geometric_mean(np.concatenate(ratios))
            common = 1 - cost_of_move(geometric_mean(partition_shares(task, interval)))
            line(
                f"{TASKS[task]} {schedule_name(interval)}",
                f"saving with planned groups {100 * planned_saving:.0f}%",
                f"with the common groups {100 * common:.0f}%",
                f"pays at {pays} of {len(ratios)} deployments",
            )
    shared_site = {
        name: sum(
            load_network(name, "Seattle").between[g].sum(0).min() for g in load_groups("common")
        )
        for name in NETWORKS
    }
    unlimited = price("R_unlimited") / np.array([shared_site[p["network"]] for p in deployments()])
    for label, ratio in (("ten models per site", q), ("any number of models per site", unlimited)):
        line(
            label,
            "saving " + percent([1 - cost_of_move(task_share(t), ratio) for t in PLANNED_TASKS]),
        )
    public_cloud()


def public_cloud():
    """Thirty clients, ten in each of three zones, with prices in dollars per GiB.

    Everybody nearby: two zones send their sum to the third. A cloud visit adds one transfer to the
    region of the cloud. Groups that span the zones need two transfers each.
    """
    between_zones, to_region = 0.01, np.array([0.02, 0.05, 0.08, 0.10, 0.11, 0.14, 0.18])
    F = 2 * between_zones
    R = F + to_region
    line("one zone per group, saving", percent([1 - task_share(task) for task in TASKS]))
    savings = []
    for task in PLANNED_TASKS:
        rows = [reached(task_visits(task, interval)) for interval in INTERVALS]
        phi = geometric_mean([geometric_mean(x[:, EVERYBODY] / x[:, RELAY]) for x in rows])
        savings.append(1 - phi * bill(1, F / R))
    line("everybody in the region, saving", percent(savings))


def time():
    heading("D. Time")
    for name in NETWORKS:
        between = load_network(name, "Seattle").between
        spans = [between[np.ix_(group, group)].max() for group in load_groups("common")]
        line(f"largest distance inside a common group, {name}", f"{max(spans):.0f} km")


def planners():
    heading("E. Which groups work?")
    for method in ("share-5000", "share-25000", "shapefl-1800", "shapefl-5000"):
        for task in PLANNED_TASKS:
            sites = planned()["sites"][task][method]
            ratios = {interval: [] for interval in INTERVALS}
            for case in planned_cases(task, method):
                net = load_network(case["network"], "Seattle")
                chosen = sites[case["network"]][partition_name(case["partition"])]
                members = load_groups(case["groups"])
                A = sum(net.between[g, h].sum() for g, h in zip(members, chosen, strict=True))
                R = A + 10 * net.to_cloud[chosen].sum()
                relay = next(p["R"] for p in deployments() if p["network"] == case["network"])
                rows = reached(case["visits"], RELAY, GROUPS)
                costs = rows[:, GROUPS] * bill(R, A) / (rows[:, RELAY] * relay)
                ratios[case["interval"]].append(costs)
            savings = [1 - geometric_mean(np.concatenate(x)) for x in ratios.values()]
            line(
                f"{METHODS[method]} with its own sites, {TASKS[task]}", f"saving {percent(savings)}"
            )
    for task in PLANNED_TASKS:
        costs = [planner_costs(task, method, without=("uunet",)) for method in METHODS]
        line(
            f"without UUNET, {TASKS[task]}, plans in the order of Table IV",
            "cost to relay " + " ".join(f"{relay:.2f}" for relay, _ in costs),
            "to everybody " + " ".join(f"{everybody:.2f}" for _, everybody in costs),
        )


def exchange():
    heading("F. Sites that exchange models, groups planned per network")
    R, F, A = (price("exchange_planned", x) for x in "RFA")
    before = np.median(price("R") / price("A_planned"))
    line(
        "F / A",
        span(F / A),
        f"median q {before:.1f} without and {np.median(R / A):.1f} with exchange",
    )
    cheaper_and_worse = {task: [0, 0, 0] for task in PLANNED_TASKS}
    for task in PLANNED_TASKS:
        plans = planned()["plans"][task]["location"]
        for interval in INTERVALS:
            costs = planned_costs(task, interval)
            ratio = costs[GROUPS] / costs[EVERYBODY]
            hop = planned_costs(task, interval, "exchange_extra_hop")
            by_partition, points = [], []
            for p in PARTITIONS[task]:
                one = planned_costs(task, interval, partitions=[p])
                by_partition.append(geometric_mean(one[GROUPS] / one[EVERYBODY]))
                lost = [
                    points_lost(
                        task, p, interval, groups=plans[n][partition_name(p)], same_epochs=True
                    )
                    for n in NETWORKS
                ]
                lost = np.mean(lost, 0)
                points.append(lost.mean())
                for stream in STREAMS:
                    one = planned_costs(task, interval, partitions=[p], streams=[stream])
                    cheaper = geometric_mean(one[GROUPS] / one[EVERYBODY]) < 1
                    count = cheaper_and_worse[task]
                    count[0] += cheaper and lost[stream] > 0
                    count[1] += lost[stream] > 0
                    count[2] += 1
            line(
                f"{TASKS[task]}, interval {interval}, groups / everybody",
                f"{geometric_mean(ratio):.2f}",
                f"at one deployment {span(ratio)}",
                f"by partition {span(by_partition)} for {span(points)} points",
                f"with one more hop {geometric_mean(hop[GROUPS] / hop[EVERYBODY]):.2f}",
            )
            always_everybody(costs)
    for task, (both, worse, runs) in cheaper_and_worse.items():
        line(
            TASKS[task], f"groups less accurate in {worse} of {runs} cases, also cheaper in {both}"
        )

    heading("F. The common groups on all networks")
    R, F, A = (price("exchange_common", x) for x in "RFA")
    line("F / A", span(F / A), f"median q {np.median(R / A):.1f}")
    own_R, own_F = price("exchange_planned", "R"), price("exchange_planned", "F")
    own_A = np.array(
        [prices()["plans"][p["network"]]["common"]["A_exchange"] for p in deployments()]
    )
    for task, title in TASKS.items():
        for interval in INTERVALS:
            table = task_visits(task, interval)
            rows = reached(table)
            costs = three_costs(table, R, F, A)
            own = three_costs(table, own_R, own_F, own_A)
            own_ratio = geometric_mean(own[GROUPS] / own[EVERYBODY])
            line(
                f"{title}, interval {interval}",
                f"psi {geometric_mean(rows[:, GROUPS] / rows[:, EVERYBODY]):.3f}",
                f"groups / everybody {geometric_mean(costs[GROUPS] / costs[EVERYBODY]):.2f}",
                f"if every schedule has its own sites {own_ratio:.2f}",
            )
            always_everybody(costs)

    heading("D. Time with exchange")
    for interval in INTERVALS:
        for rate in (100, 20, 5):
            limits = {
                "everybody": break_even_times(rate, interval, EVERYBODY, exchange=True),
                "groups": break_even_times(rate, interval, GROUPS, exchange=True),
            }
            line(
                f"interval {interval}, {rate} Mbit/s, first below",
                *(
                    f"{name} {np.median(x):.2f} s in {(x > 0).sum()} of {len(x)} networks"
                    for name, x in limits.items()
                ),
            )
    compare_baselines()
    checkpoint_policy()
    which_schedule()
    ninety()


def always_everybody(costs):
    best = np.bincount(costs.argmin(0), minlength=3)
    ratio = costs[EVERYBODY] / costs.min(0)
    line(
        "    cheapest at (relay, everybody, groups)",
        tuple(best.tolist()),
        f"always everybody costs {100 * (geometric_mean(ratio) - 1):.0f}% more",
        f"at worst {100 * (ratio.max() - 1):.0f}%",
    )


def compare_baselines():
    """One comparison per task, interval and scenario using Table V's joint hits."""
    heading("F and H. Choice of baseline with network-specific groups")
    rows = []
    for task in PLANNED_TASKS:
        task_costs = []
        for interval in INTERVALS:
            task_costs.append(planned_costs(task, interval))
            visits_by_network = [
                case["visits"] for case in planned_cases(task, "location", intervals=[interval])
            ]
            visits_all = np.concatenate(visits_by_network)
            line(
                f"{TASKS[task]}, interval {interval}, misses (relay, full, groups)",
                tuple(np.isinf(visits_all).sum(axis=0).tolist()),
                f"out of {len(visits_all)}",
            )
        costs = np.hstack(task_costs)
        rows.append(costs)
        changed = (costs[GROUPS] < costs[RELAY]) & (costs[EVERYBODY] < costs[GROUPS])
        line(f"{TASKS[task]}, full cheaper than groups, groups cheaper than relay", changed.sum())

    costs = np.hstack(rows)
    relay, full, groups = costs[RELAY], costs[EVERYBODY], costs[GROUPS]
    best = np.minimum(relay, full)
    changed = (groups < relay) & (full < groups)
    premium = groups[changed] / full[changed] - 1
    line(
        f"Of {len(groups)} comparisons",
        f"groups cheaper than relay {(groups < relay).sum()}",
        f"groups cheapest {(groups < best).sum()}",
        f"groups save at least 5% over both {(groups <= 0.95 * best).sum()}",
    )
    line(
        f"Of {changed.sum()} cases where full beats groups and groups beat relay",
        f"median group premium over full {np.median(premium) * 100:.2f}%",
        f"premium of at least 5% in {(premium >= 0.05).sum()}",
    )


def checkpoint_policy():
    """Reuse Table V's joint hits. Edge prices depend on the network alone."""
    heading("F. Full aggregation and the timing of global checkpoints")
    pairs = [(task, interval) for task in PLANNED_TASKS for interval in INTERVALS]
    R, F, A = (price("exchange_planned", k) for k in "RFA")

    def switches(omit=None, streams=STREAMS):
        count = 0
        for task, interval in pairs:
            keep = [p for p in PARTITIONS[task] if (task, p) != omit]
            relay, full, groups = planned_costs(task, interval, partitions=keep, streams=streams)
            count += ((full < groups) & (groups < relay)).sum()
        return count

    dropped = [switches((t, p)) for t in PLANNED_TASKS for p in PARTITIONS[t]]
    line("Switches when omitting one partition", min(dropped), max(dropped))
    line("Switches by mini-batch sequence", *(switches(streams=(s,)) for s in STREAMS))
    line("Scenarios with F below R", (F < R).sum(), f"of {len(R)}")
    delayed = 0
    local = []
    for network in NETWORKS:
        here = on_network(network)
        assert np.ptp(A[here]) == np.ptp(F[here]) == 0
        a, f = A[here][0], F[here][0]
        changed = 0
        for task, interval in pairs:
            relay, full, groups = planned_costs(task, interval)[:, here]
            delayed += (full > relay).sum()
            changed += ((full < groups) & (groups < relay)).sum()
            cases = planned_cases(task, "location", [network], [interval])
            table = np.concatenate([case["visits"] for case in cases])
            nr, nf, ng = reached(table).T
            group_cost = ng * (f + (AVERAGES - 1) * a)
            matched = geometric_mean(group_cost / (AVERAGES * nf * f))
            immediate = geometric_mean(group_cost / (nr * f))
            local.append((matched, immediate, np.isfinite(table).all()))
        line(f"Switches on {network}", changed)
    line("Full costs more to target than the relay", delayed)
    fourth, every, clean = np.array(local).T
    matched, immediate, complete = fourth < 1, every < 1, clean.astype(bool)
    line(f"Group wins at the edge in {len(local)} cases", matched.sum(), immediate.sum())
    line("Reversals without misses", (matched & ~immediate & complete).sum(), f"of {complete.sum()}")
    for policy, ratios in (("every fourth round", fourth), ("every global update", every)):
        # One row per network and one column per task and interval.
        means = geometric_mean(ratios.reshape(len(NETWORKS), len(pairs)), axis=0)
        line(
            f"Local evaluation, {policy}",
            f"mean group cost relative to full {means.min():.4f} to {means.max():.4f}",
            f"group savings of at least 5% in {(ratios <= 0.95).sum()} of {len(ratios)}",
        )


def which_schedule():
    heading("F and H. Which schedule to choose")
    trained = []
    for task in PLANNED_TASKS:
        title, plans = TASKS[task], plan_results(task)
        if task == "fmnist":
            for planner in ("share", "shapefl"):
                below = [p["ratio"] < 1 for p in plans if p["method"].startswith(planner)]
                line(f"{title}, F below A, {planner} plans", f"{sum(below)} of {len(below)}")
        line(f"{title}, mean psi of all plans", f"{geometric_mean([p['psi'] for p in plans]):.2f}")

        # Two methods can arrive at the same groups
        different = {(p["network"], p["partition"], p["groups"]): p for p in plans}.values()
        trained += different
        wide = [p["cost"] < 1 for p in different if p["ratio"] > 1.05]
        others = [p["cost"] < 1 for p in different if p["ratio"] <= 1.05]
        line(
            f"{title}, groups cheaper",
            f"{sum(wide)} of {len(wide)} plans with F / A above 1.05",
            f"{sum(others)} of {len(others)} others",
        )

        common = [p["psi"] for p in different if p["groups"] == "common"]
        new = [p for p in different if p["groups"] != "common"]
        line(f"{title}, common and other assignments", len(common), len(new))
        cost = np.array([p["cost"] for p in new])
        psi = geometric_mean(common)
        predicted = np.array([proposition(psi, p["ratio"], p["network"]) for p in new])
        right = (predicted < 1) == (cost < 1)
        cheapest = np.minimum(cost, 1)
        paid = geometric_mean(np.where(predicted < 1, cost, 1) / cheapest)
        paid_everybody = geometric_mean(1 / cheapest)
        by_price = np.array([p["ratio"] > 1 for p in new])
        paid_price = geometric_mean(np.where(by_price, cost, 1) / cheapest)
        line(
            f"{title}, choosing the cheaper intermediate round",
            f"{(by_price == (cost < 1)).sum()} of {len(new)} correct",
            f"excess cost by price {100 * (paid_price - 1):.2f}%",
            f"with estimated visits {100 * (paid - 1):.2f}%",
        )
        line(
            f"{title}, psi from the common groups {psi:.3f}",
            f"by partition {span(common)}",
        )
        line(
            f"{title}, cheaper schedule named by Proposition 2",
            f"{right.sum()} of {len(new)}",
            f"by always everybody {(cost >= 1).sum()}",
            f"extra cost {100 * (paid - 1):.1f}% and {100 * (paid_everybody - 1):.1f}%",
        )

    # Largest saving that the prices allow if psi is at least one
    limit = np.array([(1 - 1 / AVERAGES) * (1 - 1 / p["ratio"]) for p in trained])
    saving = 1 - np.array([p["cost"] for p in trained])
    line(
        "all tasks, prices leave less than 5% to gain",
        f"{(limit < 0.05).sum()} of {len(trained)} plans",
        f"{(saving >= 0.05).sum()} plans save 5% or more",
        f"{((limit < 0.05) & (saving >= 0.05)).sum()} of them ruled out",
        f"largest saving ruled out {100 * saving[limit < 0.05].max():.1f}%",
    )
    below = [p["psi"] for p in trained if p["psi"] < 1]
    line("all tasks, psi below 1", f"{len(below)} plans", f"lowest {min(below):.3f}")


def ninety():
    heading("F. 90 clients")
    rows = prices_ninety()["ninety-ten"]
    for key in ("exchange", "exchange_extra_hop"):
        R, F, A = (np.array([row[key][x] for row in rows]) for x in "RFA")
        for interval in INTERVALS:
            tables = [
                visits("fmnist", p, interval, groups="ninety-ten", goals="ninety") for p in NINETY
            ]
            costs = three_costs(np.concatenate(tables), R, F, A)
            ratio = costs[GROUPS] / costs[EVERYBODY]
            line(
                f"{key}, interval {interval}",
                f"F / A {F[0] / A[0]:.1f}",
                f"everybody / relay {geometric_mean(costs[EVERYBODY]):.2f}",
                f"groups / everybody {geometric_mean(ratio):.2f}",
                f"groups cheaper at {(ratio < 1).sum()} of {len(ratio)}",
            )
    lost = [
        np.mean(
            [points_lost("fmnist", p, i, groups="ninety-ten", same_epochs=True) for p in NINETY]
        )
        for i in INTERVALS
    ]
    line("points lost against everybody", span(lost, 1))


def best_accuracy(partition, schedules):
    """Best accuracy that any of the schedules reaches, mean over the mini-batch sequences."""
    return np.mean(
        [max(accuracy("fmnist", partition, s, *x).max() for x in schedules) for s in STREAMS]
    )


def best_period_visits(partition, trial, charged):
    """Cloud visits of a relay whose interval is picked for every target in a trial run."""
    runs = {
        stream: np.array(
            [
                [
                    visits_to_target(accuracy("fmnist", partition, stream, i), t)
                    for i, _ in TUNED_RELAY
                ]
                for t in targets("fmnist")
            ]
        )
        for stream in STREAMS
    }
    pick = runs[trial].argmin(1)[:, None]
    found = np.isfinite(runs[trial].min(1))
    return np.where(found, np.take_along_axis(runs[charged], pick, 1)[:, 0], np.inf)


def registered_wins(rate):
    """Partitions of Fashion-MNIST in which the tuned grouped side passes the registered test.

    It must cost at most 0.97 of the tuned relay over at least four targets, reach at least eight
    targets at half of the deployments, and miss at most 5% more targets than the relay.
    """
    wins = 0
    for partition in PARTITIONS["fmnist"]:
        groups = tuned_cost("fmnist", partition, TUNED_GROUPS, rate)
        relay = tuned_cost("fmnist", partition, TUNED_RELAY, rate)
        cost, compared = compare_tuned(groups, relay)
        served = np.isfinite(groups).mean(1) >= 0.5
        extra = np.isinf(groups).mean() - np.isinf(relay).mean()
        wins += cost <= 0.97 and compared >= 4 and served.sum() >= 8 and extra <= 0.05
    return wins


def tuning():
    heading("G. Tuning both sides")
    for interval in INTERVALS:
        ratios = []
        for partition in PARTITIONS["fmnist"]:
            for trial, charged in ((0, 1), (1, 0)):
                relay = best_period_visits(partition, trial, charged)
                grouped = visits("fmnist", partition, interval, streams=[charged])[:, GROUPS]
                both = np.isfinite(relay) & np.isfinite(grouped)
                ratios.append(grouped[both] / relay[both])
        cost = cost_of_move(geometric_mean(np.concatenate(ratios)))
        line(f"{schedule_name(interval)} against a tuned relay", f"{100 * (1 - cost):.0f}% cheaper")

    gaps = [
        100 * (best_accuracy(p, TUNED_RELAY) - best_accuracy(p, TUNED_GROUPS))
        for p in PARTITIONS["fmnist"]
    ]
    line("best accuracy with a cloud visit every 80 epochs, points below the relay", span(gaps, 1))
    line("registered test at learning rate 0.03", f"{registered_wins(0.03)} of 9 partitions")
    line(
        "at learning rate 0.1, without the relaxed starts that both sides could use",
        f"{registered_wins(0.1)} of 9 partitions",
    )

    trials = EARLIER["cifar10"]
    for partition in trials:
        groups = tuned_cost("cifar10", partition, TUNED_GROUPS, trials=trials)
        relay = tuned_cost("cifar10", partition, TUNED_RELAY, trials=trials)
        line(
            f"repetition on CIFAR-10, {partition_name(partition)}",
            f"{100 * (1 - compare_tuned(groups, relay)[0]):.0f}% cheaper",
            f"missed {np.isinf(groups).sum()} and {np.isinf(relay).sum()} of {groups.size}",
        )


if __name__ == "__main__":
    setup()
    main_result()
    break_even()
    time()
    planners()
    exchange()
    tuning()
