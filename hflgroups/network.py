"""Operator networks from the Internet Topology Zoo, with clients at some of their nodes."""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

TOPOLOGY_DIR = Path(__file__).resolve().parents[1] / "topologies"
NETWORKS = {
    "geant2010": "Geant2010",
    "tinet": "Tinet",
    "uunet": "Uunet",
    "viatel": "VtlWavenet2011",
}
CLOUDS = {
    "Seattle": (47.6062, -122.3321),
    "Virginia": (39.04, -77.49),
    "Frankfurt": (50.11, 8.68),
    "Singapore": (1.35, 103.82),
}
# Price of a kilometre towards the cloud, relative to a kilometre inside the network
PRICE_FACTORS = (10, 20, 40)

EARTH_RADIUS_KM = 6371.0
GRAPHML = {"g": "http://graphml.graphdrawing.org/xmlns"}


@dataclass
class Network:
    """Distances in kilometres between the clients, and from each client to the cloud.

    A site is always at the location of a client, so `between` also holds the distances
    from clients to sites and between sites.
    """

    between: np.ndarray
    to_cloud: np.ndarray

    def __len__(self):
        return len(self.to_cloud)


def great_circle(a, b):
    """Distance in kilometres between two (latitude, longitude) points."""
    lat_a, lon_a = map(math.radians, a)
    lat_b, lon_b = map(math.radians, b)
    h = (
        math.sin((lat_b - lat_a) / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin((lon_b - lon_a) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def read_topology(name):
    """Return the node positions and the links of a network.

    Nodes without a label, a position or a link are left out.
    """
    root = ET.parse(TOPOLOGY_DIR / f"{NETWORKS[name]}.graphml").getroot()
    fields = {
        key.get("id"): key.get("attr.name")
        for key in root.findall("g:key", GRAPHML)
        if key.get("for") == "node"
    }
    graph = root.find("g:graph", GRAPHML)

    position = {}
    for node in graph.findall("g:node", GRAPHML):
        value = {
            fields[data.get("key")]: (data.text or "").strip()
            for data in node.findall("g:data", GRAPHML)
            if data.get("key") in fields
        }
        named = value.get("label", "").lower() not in ("", "none", "null")
        if named and value.get("Latitude") and value.get("Longitude"):
            position[node.get("id")] = (float(value["Latitude"]), float(value["Longitude"]))

    pairs = {
        tuple(sorted((edge.get("source"), edge.get("target"))))
        for edge in graph.findall("g:edge", GRAPHML)
    }
    pairs = [(a, b) for a, b in pairs if a != b and a in position and b in position]
    linked = {node for pair in pairs for node in pair}
    nodes = [node for node in position if node in linked]
    index = {node: i for i, node in enumerate(nodes)}
    return [position[node] for node in nodes], [(index[a], index[b]) for a, b in pairs]


def load_network(name, cloud, clients=30, seed=123):
    """Place clients at randomly drawn nodes and measure shortest paths.

    The draw does not depend on the cloud. Its traffic leaves the network at the node that is
    closest to the cloud.
    """
    nodes, links = read_topology(name)
    length = [great_circle(nodes[a], nodes[b]) for a, b in links]
    start, end = np.array(links).T
    graph = coo_matrix((length, (start, end)), shape=(len(nodes), len(nodes)))
    path = shortest_path(graph, directed=False)
    for i, j in np.argwhere(np.isinf(path)):
        # Two parts of the network without a link between them: use the direct distance
        path[i, j] = great_circle(nodes[i], nodes[j])

    last_leg = [great_circle(node, CLOUDS[cloud]) for node in nodes]
    gateway = int(np.argmin(last_leg))
    drawn = np.random.default_rng(seed).choice(len(nodes), size=clients, replace=False)
    chosen = np.sort(drawn)
    return Network(path[np.ix_(chosen, chosen)], path[chosen, gateway] + last_leg[gateway])
