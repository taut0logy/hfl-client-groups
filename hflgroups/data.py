"""Datasets kept in memory as tensors, and their split among the clients."""

import os
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torchvision import datasets

DATA_DIR = Path(os.environ.get("HFL_DATA", Path(__file__).resolve().parents[1] / "data"))
FEMNIST_URL = "https://storage.googleapis.com/tff-datasets-public/fed_emnist.tar.bz2"

# Mean and standard deviation of the color channels
CIFAR_SCALE = {
    "CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "CIFAR100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


@dataclass
class Images:
    x: torch.Tensor
    y: torch.Tensor
    classes: int
    augment: bool = False


def load(task, split, clients, seed):
    """Return training images, test images and {client: indices of its training images}."""
    if task == "femnist":
        return femnist(clients, seed)
    if task == "fmnist":
        train, test, per_client = fashion_mnist(train=True), fashion_mnist(train=False), 180
    else:
        train, test, per_client = cifar(task, train=True), cifar(task, train=False), 720
    if split == "shards":
        parts = split_shards(train.y.numpy(), clients, seed, per_client)
    else:
        parts = split_dirichlet(train.y.numpy(), clients, seed, per_client)
    return train, test, parts


def fashion_mnist(train):
    data = datasets.FashionMNIST(DATA_DIR, train=train, download=True)
    return Images(data.data.float().unsqueeze(1) / 255.0, data.targets.long(), 10)


def cifar(task, train):
    name = task.upper()
    data = getattr(datasets, name)(DATA_DIR, train=train, download=True)
    mean, std = (torch.tensor(values).view(1, 3, 1, 1) for values in CIFAR_SCALE[name])
    x = (torch.tensor(data.data).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    return Images(x, torch.tensor(data.targets).long(), len(data.classes), augment=train)


def femnist(clients, seed, min_images=200, test_images=10000):
    """Give every client one writer, drawn among those with at least `min_images` images."""
    folder = DATA_DIR / "femnist"
    if not (folder / "fed_emnist_train.h5").exists():
        download_femnist(folder)

    rng = np.random.default_rng(seed)
    x, y, parts, start = [], [], {}, 0
    with h5py.File(folder / "fed_emnist_train.h5") as file:
        writers = file["examples"]
        eligible = sorted(w for w in writers if len(writers[w]["label"]) >= min_images)
        drawn = sorted(rng.choice(len(eligible), size=clients, replace=False).tolist())
        for client, i in enumerate(drawn):
            writer = writers[eligible[i]]
            x.append(np.asarray(writer["pixels"], np.float32))
            y.append(np.asarray(writer["label"], np.int64))
            parts[client] = list(range(start, start + len(y[-1])))
            start += len(y[-1])
    with h5py.File(folder / "fed_emnist_test.h5") as file:
        writers = file["examples"]
        test_x = np.concatenate([np.asarray(writers[w]["pixels"], np.float32) for w in writers])
        test_y = np.concatenate([np.asarray(writers[w]["label"], np.int64) for w in writers])
    pick = rng.choice(len(test_y), size=min(test_images, len(test_y)), replace=False)

    train = femnist_images(np.concatenate(x), np.concatenate(y))
    return train, femnist_images(test_x[pick], test_y[pick]), parts


def femnist_images(pixels, labels):
    # The files store a white background as 1
    return Images(1.0 - torch.tensor(pixels).unsqueeze(1), torch.tensor(labels), 62)


def download_femnist(folder):
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "fed_emnist.tar.bz2"
    urllib.request.urlretrieve(FEMNIST_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")
    archive.unlink()


def split_shards(labels, clients, seed, images_per_client=180, shard_size=15, classes_per_client=4):
    """Give every client shards of equal size from a few randomly drawn classes."""
    shards_per_client = images_per_client // shard_size
    per_class = shards_per_client // classes_per_client
    rng = np.random.default_rng(seed)
    classes = range(len(np.unique(labels)))

    shards = {}
    for c in classes:
        images = np.where(labels == c)[0].tolist()
        rng.shuffle(images)
        count = len(images) // shard_size
        shards[c] = [images[i * shard_size : (i + 1) * shard_size] for i in range(count)]
    if sum(map(len, shards.values())) < 2 * clients * shards_per_client:
        raise ValueError("the split needs at least twice as many images as it hands out")

    parts = {}
    for client in range(clients):
        left = [c for c in classes if len(shards[c]) >= per_class]
        parts[client] = []
        for c in rng.choice(left, classes_per_client, replace=False):
            for _ in range(per_class):
                parts[client] += shards[c].pop()
    return parts


def split_dirichlet(labels, clients, seed, images_per_client=180, alpha=0.3):
    """Draw the class mix of every client from a Dirichlet distribution."""
    rng = np.random.default_rng(seed)
    classes = int(labels.max()) + 1
    pool = {c: rng.permutation(np.where(labels == c)[0]).tolist() for c in range(classes)}

    parts = {}
    for client in range(clients):
        available = np.array([len(pool[c]) > 0 for c in range(classes)])
        mix = rng.dirichlet(np.full(classes, alpha)) * available
        counts = rng.multinomial(images_per_client, mix / mix.sum())
        parts[client] = []
        for c, count in enumerate(counts):
            parts[client] += pool[c][:count]
            del pool[c][:count]
    return parts
