import pytest
import torch

from hflgroups import models
from hflgroups.data import Images, split_dirichlet, split_shards
from hflgroups.training import Federation


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def federation(stream=0):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(80, 1, 28, 28, generator=generator)
    y = torch.randint(0, 10, (80,), generator=generator)
    images = Images(x, y, 10)
    parts = {client: list(range(20 * client, 20 * client + 20)) for client in range(4)}
    model = models.build("fmnist", seed=1)
    return Federation(model, images, images, parts, rate=0.05, seed=1, stream=stream)


def test_one_group_with_everybody_trains_like_the_relay():
    everybody = [[0, 1, 2, 3]]
    relay, nearby = federation(), federation()
    relay_history = relay.run(everybody, interval=1, averages=1, epochs=4)
    nearby_history = nearby.run(everybody, interval=1, averages=2, epochs=4)
    assert relay_history[::2] == nearby_history
    for name, value in relay.state().items():
        assert torch.equal(value, nearby.state()[name])


def test_runs_repeat_and_streams_differ():
    weights = []
    for stream in (0, 0, 1):
        run = federation(stream)
        run.run([[0, 1], [2, 3]], interval=1, averages=2, epochs=2)
        weights.append(torch.cat([value.flatten() for value in run.state().values()]))
    assert torch.equal(weights[0], weights[1])
    assert not torch.equal(weights[0], weights[2])


def test_clients_do_not_share_images():
    generator = torch.Generator().manual_seed(0)
    labels = torch.randint(0, 10, (20000,), generator=generator).numpy()
    for parts in (split_shards(labels, 30, 0), split_dirichlet(labels, 30, 0)):
        used = [image for part in parts.values() for image in part]
        assert len(used) == len(set(used)) == 30 * 180
