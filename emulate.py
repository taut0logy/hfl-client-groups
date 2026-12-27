"""Measure how long models travel through an emulated network.

Every node is a Linux network namespace, every link a pair of virtual interfaces with a limited
rate and the propagation delay of its length. The cloud is one more node behind the gateway. All
models travel over TCP along the transfer trees in emulation/.

    sudo python3 emulate.py --self-test
    sudo python3 emulate.py uunet Frankfurt --out uunet-Frankfurt.json

Needs Linux, root, and the ip and tc commands of iproute2. No Python packages are used.
"""

import argparse
import array
import asyncio
import errno
import itertools
import json
import math
import os
import random
import socket
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FLOATS = 61706  # parameters of LeNet-5
MODEL_BYTES = 4 * FLOATS
LINK_RATE = 100  # Mbit/s
CLOUD_RATES = (100, 20, 5)  # Mbit/s
KM_PER_MS = 200.0  # speed of light in fibre
QUEUE_PACKETS = 5000  # holds a whole round, so that no packet is dropped
TIMEOUT = 120  # seconds for one round

# Below the ports that the kernel hands out to clients
ports = itertools.cycle(range(5000, 30000))


def run(*command, script=None):
    result = subprocess.run(command, input=script, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)}: {result.stderr.strip()[:500]}")


class EmulatedNetwork:
    """Nodes 0 to `nodes` - 1 and the cloud, which has the number `nodes`.

    `links` holds (node, node, kilometres).
    """

    def __init__(self, nodes, links, gateway, cloud_km):
        self.cloud = nodes
        self.names = [f"hfl{i}" for i in range(nodes + 1)]
        self.links = [tuple(link) for link in links] + [(gateway, self.cloud, cloud_km)]
        self.listeners = {}
        self.home = os.open("/proc/thread-self/ns/net", os.O_RDONLY)
        self.namespaces = []
        try:
            for name in self.names:
                run("ip", "netns", "add", name)
                self.namespaces.append(os.open(f"/run/netns/{name}", os.O_RDONLY))
            self.create_links()
            self.set_routes()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.leave()
        for listener in self.listeners.values():
            listener.close()
        for namespace in self.namespaces:
            os.close(namespace)
        for name in self.names:
            subprocess.run(["ip", "netns", "del", name], capture_output=True)

    def enter(self, node):
        """Create the next sockets of this thread in the namespace of a node."""
        os.setns(self.namespaces[node], os.CLONE_NEWNET)

    def leave(self):
        os.setns(self.home, os.CLONE_NEWNET)

    @staticmethod
    def address(node):
        return f"10.1.0.{node + 1}"

    def create_links(self):
        pairs = [
            f"link add l{k} netns {self.names[a]} type veth peer name l{k} netns {self.names[b]}"
            for k, (a, b, _) in enumerate(self.links)
        ]
        run("ip", "-batch", "-", script="\n".join(pairs) + "\n")
        for node, name in enumerate(self.names):
            self.enter(node)
            # Without saved metrics, a round cannot profit from the one before it
            for setting in ("ip_forward", "tcp_no_metrics_save"):
                Path(f"/proc/sys/net/ipv4/{setting}").write_text("1")
            self.leave()

            interfaces = [f"addr add {self.address(node)}/32 dev lo", "link set lo up"]
            shaping = []
            for k, (a, b, km) in enumerate(self.links):
                if node not in (a, b):
                    continue
                side = 1 if node == a else 2
                delay = max(1, round(1000 * km / KM_PER_MS))
                interfaces += [
                    f"addr add 10.2.{k}.{side}/30 dev l{k}",
                    f"link set l{k} up gso_max_segs 1",
                ]
                shaping += [
                    f"qdisc add dev l{k} root handle 1: htb default 1",
                    f"class add dev l{k} parent 1: classid 1:1 htb rate {LINK_RATE}mbit "
                    "burst 3000 cburst 3000",
                    f"qdisc add dev l{k} parent 1:1 netem delay {delay}us limit {QUEUE_PACKETS}",
                ]
            run("ip", "-n", name, "-batch", "-", script="\n".join(interfaces) + "\n")
            run("tc", "-n", name, "-batch", "-", script="\n".join(shaping) + "\n")

    def set_routes(self):
        for node, name in enumerate(self.names):
            routes = []
            for target, k in self.first_links(node).items():
                other_side = 2 if self.links[k][0] == node else 1
                routes.append(
                    f"route add {self.address(target)}/32 via 10.2.{k}.{other_side} "
                    f"src {self.address(node)}"
                )
            run("ip", "-n", name, "-batch", "-", script="\n".join(routes) + "\n")

    def first_links(self, start):
        """First link of the shortest path from one node to every other node."""
        distance, first = {start: 0.0}, {}
        left = set(range(len(self.names)))
        while left:
            node = min(left, key=lambda n: distance.get(n, math.inf))
            if node not in distance:
                raise ValueError("the network is not connected")
            left.remove(node)
            for k, (a, b, km) in enumerate(self.links):
                if node not in (a, b):
                    continue
                neighbour = b if node == a else a
                if distance[node] + km < distance.get(neighbour, math.inf):
                    distance[neighbour] = distance[node] + km
                    first[neighbour] = first.get(node, k)
        return first

    def set_cloud_rate(self, mbit):
        k = len(self.links) - 1
        for node in self.links[k][:2]:
            change = f"class change dev l{k} parent 1: classid 1:1 htb rate {mbit}mbit"
            run("tc", "-n", self.names[node], *change.split(), "burst", "3000", "cburst", "3000")

    def listen(self, sender, receiver, step):
        """Open the socket on which `receiver` waits for `sender` in one step of a round.

        Two steps can use the same pair of nodes at the same time, and asyncio allows one waiter
        per socket.
        """
        if (sender, receiver, step) in self.listeners:
            return
        self.enter(receiver)
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.leave()
        self.listeners[sender, receiver, step] = listener
        listener.setblocking(False)
        for port in itertools.islice(ports, 200):
            try:
                listener.bind((self.address(receiver), port))
                break
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
        listener.listen(1)

    def sent(self):
        """Bytes and packets sent so far, for both directions of every link."""
        counters = []
        for node in range(len(self.names)):
            self.enter(node)
            lines = Path("/proc/thread-self/net/dev").read_text().splitlines()[2:]
            self.leave()
            fields = (line.split(":") for line in lines)
            counters.append({name.strip(): values.split() for name, values in fields})
        return [
            [tuple(map(int, counters[node][f"l{k}"][8:10])) for node in (a, b)]
            for k, (a, b, _) in enumerate(self.links)
        ]


async def send(net, sender, receiver, data, step):
    """Send one model over a new connection and return the bytes that arrive."""
    if sender == receiver:
        return data
    loop = asyncio.get_running_loop()
    listener = net.listeners[sender, receiver, step]
    net.enter(sender)
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    net.leave()
    client.setblocking(False)

    async def upload():
        await loop.sock_connect(client, listener.getsockname())
        await loop.sock_sendall(client, data)

    async def download():
        connection, _ = await loop.sock_accept(listener)
        with connection:
            connection.setblocking(False)
            received, count = bytearray(len(data)), 0
            while count < len(received):
                size = await loop.sock_recv_into(connection, memoryview(received)[count:])
                if not size:
                    raise ConnectionError("connection closed early")
                count += size
            return received

    with client:
        received, _ = await asyncio.gather(download(), upload())
    return received


def add_models(parts):
    values = (array.array("f", bytes(part)) for part in parts)
    return array.array("f", map(sum, zip(*values, strict=True))).tobytes()


async def one_round(net, sites, chain, models=None):
    """Send all models up, and their average back to every client.

    The members of `sites` {site: [members]} send to their site. The sites send their sums to the
    first node of `chain`, which passes the total on to the next, and the average returns the same
    way. With an empty chain every site averages its own members. Without `models` {node: bytes}
    the content is blank and only the time counts.

    Returns the duration, the time at which the way back starts (None without a chain), and the
    model that every client receives.
    """
    blank = bytes(MODEL_BYTES)
    received = {}

    async def collect(site, members):
        parts = await asyncio.gather(
            *(send(net, n, site, models[n] if models else blank, "member to site") for n in members)
        )
        total = add_models(parts) if models else blank
        return await send(net, site, chain[0], total, "site to hub") if chain else total

    async def spread(site, members, model):
        if chain:
            model = await send(net, chain[0], site, model, "hub to site")
        copies = await asyncio.gather(
            *(send(net, site, n, model, "site to member") for n in members)
        )
        received.update(zip(members, copies, strict=True))

    async def site_average(site, members):
        await spread(site, members, await collect(site, members))

    # All sockets are open before the clock starts
    pairs = {(n, site, "member to site", "site to member") for site in sites for n in sites[site]}
    pairs |= {(site, chain[0], "site to hub", "hub to site") for site in sites if chain}
    pairs |= {(a, b, "up the chain", "down the chain") for a, b in itertools.pairwise(chain)}
    for a, b, up, down in pairs:
        if a != b:
            net.listen(a, b, up)
            net.listen(b, a, down)

    start, turn = time.perf_counter(), None
    if chain:
        parts = await asyncio.gather(*(collect(site, sites[site]) for site in sites))
        model = add_models(parts) if models else blank
        for a, b in itertools.pairwise(chain):
            model = await send(net, a, b, model, "up the chain")
        turn = time.perf_counter() - start
        for a, b in itertools.pairwise(chain[::-1]):
            model = await send(net, a, b, model, "down the chain")
        await asyncio.gather(*(spread(site, sites[site], model) for site in sites))
    else:
        await asyncio.gather(*(site_average(site, sites[site]) for site in sites))
    return time.perf_counter() - start, turn, received


def measure(net, sites, chain, rounds):
    """Durations and traffic. Seconds up and down are medians; the traffic is of the last round."""
    times, turns = [], []
    longest = max(km for _, _, km in net.links)
    for _ in range(rounds):
        before = net.sent()
        duration, turn, _ = asyncio.run(asyncio.wait_for(one_round(net, sites, chain), TIMEOUT))
        times.append(duration)
        turns.append(turn)
        # Let the last acknowledgements arrive before the counters are read
        time.sleep(0.05 + 4 * longest / KM_PER_MS / 1000)
        traffic = [
            [(new[0] - old[0], new[1] - old[1]) for new, old in zip(*link, strict=True)]
            for link in zip(net.sent(), before, strict=True)
        ]

    result = {"times": times, "median": statistics.median(times)}
    if chain:
        result["up"] = statistics.median(turns)
        down = (total - turn for total, turn in zip(times, turns, strict=True))
        result["down"] = statistics.median(down)
    directions = [way for link in traffic for way in link]
    inside = zip(net.links[:-1], traffic[:-1], strict=True)
    result["byte_km"] = sum(km * (one[0] + two[0]) for (_, _, km), (one, two) in inside)
    result["cloud_bytes"] = [way[0] for way in traffic[-1]]
    result["peak_link_bytes"] = max(size for size, _ in directions)
    result["mean_packet"] = max(size / packets for size, packets in directions if packets)
    return result


def average_error(net, sites, chain):
    """Largest relative error of the average that arrives, for random models and weights."""
    rng = random.Random(1)
    clients = [n for members in sites.values() for n in members]
    weights = [rng.random() for _ in clients]
    models = {
        n: array.array("f", (w / sum(weights) * rng.gauss(0, 0.1) for _ in range(FLOATS)))
        for n, w in zip(clients, weights, strict=True)
    }
    content = {n: model.tobytes() for n, model in models.items()}
    _, _, received = asyncio.run(asyncio.wait_for(one_round(net, sites, chain, content), TIMEOUT))
    if set(received) != set(clients):
        raise RuntimeError("some clients received no model")
    worst = 0.0
    for members in sites.values():
        averaged = clients if chain else members
        expected = [sum(values) for values in zip(*(models[n] for n in averaged), strict=True)]
        got = array.array("f", bytes(received[members[-1]]))
        error = max(abs(x - y) for x, y in zip(expected, got, strict=True))
        worst = max(worst, error / max(map(abs, expected)))
    return worst


def emulate(place, rounds):
    """Measure all transfer trees of one network and cloud site."""
    node = place["clients"]

    def at_nodes(sites):
        return {node[int(site)]: [node[n] for n in members] for site, members in sites.items()}

    network = (place["nodes"], place["links"], place["gateway"], place["cloud_km"])
    with EmulatedNetwork(*network) as net:
        groups = at_nodes(place["groups"])
        everybody = at_nodes(place["everybody"]["sites"])
        hub = node[place["everybody"]["hub"]]
        result = {
            "groups": measure(net, groups, [], rounds),
            "everybody": measure(net, everybody, [hub], rounds),
            "relay": {factor: {} for factor in place["relay"]},
            "relay_exchange": {factor: {} for factor in place["relay_exchange"]},
        }
        for rate in CLOUD_RATES:
            net.set_cloud_rate(rate)
            done = {}
            for factor in place["relay"]:
                tree = place["relay_exchange"][factor]
                trees = {
                    "relay": (place["relay"][factor], [net.cloud]),
                    "relay_exchange": (tree["sites"], [node[tree["hub"]], net.cloud]),
                }
                for name, (sites, chain) in trees.items():
                    # Different price factors often lead to the same tree
                    key = json.dumps([sites, chain])
                    if key not in done:
                        done[key] = measure(net, at_nodes(sites), chain, rounds)
                    result[name][factor][str(rate)] = done[key]
        result["largest_error"] = max(
            average_error(net, groups, []), average_error(net, everybody, [hub])
        )
    return result


def expected_time(rate, delay, transfers=1):
    """Seconds for one model: handshake, slow start from ten packets, and the time on the wire."""
    round_trips = math.ceil(math.log2(MODEL_BYTES / 1448 / 10 + 1))
    return 2 * delay * (1 + round_trips) + transfers * MODEL_BYTES * 8 / (rate * 1e6)


def self_test():
    """Compare the times on a line of four nodes with the expected ones, and check the averages."""
    line = [(0, 1, 400.0), (1, 2, 400.0), (2, 3, 400.0)]
    with EmulatedNetwork(4, line, gateway=0, cloud_km=2000.0) as net:
        single = measure(net, {3: [2]}, [], 3)
        expected = 2 * expected_time(LINK_RATE, 0.002)
        print(f"one link: {single['median']:.3f} s, expected about {expected:.3f} s")
        assert 0.6 * expected < single["median"] < 1.4 * expected
        assert 1 < single["byte_km"] / 400 / (2 * MODEL_BYTES) < 1.12
        assert single["mean_packet"] <= 1514

        sites = {0: [0, 1], 3: [2, 3]}
        for rate in CLOUD_RATES:
            net.set_cloud_rate(rate)
            result = measure(net, sites, [net.cloud], 2)
            # The slower branch is 2 -> 3 -> cloud. It shares the cloud link with site 0.
            expected = 2 * (expected_time(LINK_RATE, 0.002) + expected_time(rate, 0.016, 2))
            print(f"cloud at {rate} Mbit/s: {result['median']:.3f} s, about {expected:.3f} s")
            assert 0.6 * expected < result["median"] < 1.4 * expected
            assert 2 < result["cloud_bytes"][0] / MODEL_BYTES < 2.25

        error = max(average_error(net, sites, chain) for chain in ([], [net.cloud], [1, net.cloud]))
        print(f"largest error of an average: {error:.1e}")
        assert error < 1e-5
    print("passed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("network", nargs="?", choices=["geant2010", "tinet", "uunet", "viatel"])
    parser.add_argument(
        "cloud", nargs="?", choices=["Seattle", "Virginia", "Frankfurt", "Singapore"]
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not (args.network and args.cloud and args.out):
        parser.error("give a network, a cloud site and --out")

    places = json.loads((ROOT / f"emulation/{args.network}.json").read_text())
    result = emulate(places[args.cloud], args.rounds)
    args.out.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
