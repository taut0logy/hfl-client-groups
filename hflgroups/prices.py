"""Lowest traffic price of each way to average the models once.

Prices are in kilometres times the price of a kilometre inside the network. The size of the model
and the price level cancel in every comparison and are left out. The letters follow the paper:

R   a cloud visit, all clients averaged at the cloud
A   a round of group averages, every group averaged at one site
F   all clients averaged nearby, at one site

With exchange, sites may also send models to each other. A model or a sum of models can then stop
at one site on its way, or at two sites with an extra hop.
"""

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import csr_matrix, eye, hstack, kron, vstack

SITE_CAPACITY = 10  # models that a site adds up into one upload


def place_sites(distance, opening, capacity, sites=None, time_limit=600.0):
    """Assign every client to a site at the lowest total price, solved to optimality.

    distance[n, h] is the price from client n to site h and opening[h] the price of using site h.
    A site takes at most `capacity` clients. `sites` fixes the number of sites that are used.
    Returns the price and the plan as {site: [clients]}.
    """
    clients, places = distance.shape
    one_site_each = hstack(
        [kron(eye(clients), np.ones((1, places))), csr_matrix((clients, places))]
    )
    within_capacity = hstack([kron(np.ones((1, clients)), eye(places)), -capacity * eye(places)])
    only_open_sites = hstack([eye(clients * places), -kron(np.ones((clients, 1)), eye(places))])
    constraints = [
        LinearConstraint(csr_matrix(one_site_each), 1, 1),
        LinearConstraint(csr_matrix(vstack([within_capacity, only_open_sites])), -np.inf, 0),
    ]
    if sites is not None:
        open_sites = np.r_[np.zeros(clients * places), np.ones(places)]
        constraints.append(LinearConstraint(csr_matrix(open_sites), sites, sites))

    result = milp(
        np.r_[distance.ravel(), opening] / distance.mean(),
        integrality=np.ones(clients * places + places),
        bounds=Bounds(0, 1),
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": 1e-7},
    )
    if result.status != 0:
        raise RuntimeError(f"not solved to optimality: {result.message}")

    site = result.x[: clients * places].reshape(clients, places).argmax(1)
    plan = {int(h): np.flatnonzero(site == h).tolist() for h in np.unique(site)}
    price = distance[np.arange(clients), site].sum() + sum(opening[h] for h in plan)
    return float(price), plan


def cloud_visit(net, factor, capacity=SITE_CAPACITY):
    """R without exchange: every site sends its sum straight to the cloud."""
    return place_sites(net.between, factor * net.to_cloud, capacity)[0]


def group_round(net, groups):
    """A without exchange: every group meets at a site of its own."""
    price = np.array([net.between[list(group)].sum(0) for group in groups])
    return float(price[linear_sum_assignment(price)].sum())


def cheapest_groups(net, count=3):
    """Split the clients into `count` equal groups with the lowest A."""
    price, plan = place_sites(net.between, np.zeros(len(net)), len(net) // count, count)
    return price, sorted(plan.values())


def group_round_exchange(net, groups):
    """A with exchange: the models of a group may be added up at sites on the way."""
    total = 0.0
    for group in groups:
        near = net.between[list(group)]
        best = math.inf
        for hub in np.argsort(near.sum(0)):
            to_hub = net.between[:, hub]
            lower_bound = near.min(1).sum() + to_hub.min()
            if lower_bound < best:
                best = min(best, place_sites(near, to_hub, len(group))[0])
        total += best
    return total


# The next three functions return one price per site: that of bringing the sum of all models there.


def to_hub(net, hubs=None, capacity=SITE_CAPACITY):
    """Clients to sites, sites to the hub, with the cheapest sites for every hub."""
    hubs = range(len(net)) if hubs is None else hubs
    return np.array([place_sites(net.between, net.between[:, hub], capacity)[0] for hub in hubs])


def to_hub_through_groups(net, groups):
    """The same if every site has to collect one of the given groups."""
    to_site = np.array([net.between[list(group)].sum(0) for group in groups])
    prices = []
    for hub in range(len(net)):
        via = to_site + net.between[:, hub]
        prices.append(via[linear_sum_assignment(via)].sum())
    return np.array(prices)


def to_hub_extra_hop(net, trees):
    """Clients to sites, sites to one site per group, and from there to the hub."""
    return (trees[:, :, None] + net.between[None]).min(1).sum(0)


def group_trees(net, group):
    """Price of bringing the sum of one group to every site."""
    near = net.between[list(group)]
    return np.array(
        [place_sites(near, net.between[:, hub], len(group))[0] for hub in range(len(net))]
    )


def cloud_visit_exchange(visit, collected, last_leg):
    """R with exchange: the cheaper of a visit without it and of one site that collects everything.

    `collected` holds the price of collecting all models at each site, `last_leg` the price from
    each site to the cloud.
    """
    return min(visit, float((collected + last_leg).min()))
