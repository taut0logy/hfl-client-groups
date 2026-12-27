"""Federated training of all clients on one machine.

Every client draws its mini-batches from a random stream of its own that depends only on the seed,
the client and the local epoch. All schedules and groups therefore see the same mini-batches in the
same order and differ only in where the models are averaged.
"""

import torch
import torch.nn.functional as F

TEST_BATCH = 1000


def average(states, weights):
    total = float(sum(weights))
    return {
        name: sum(
            state[name] * (weight / total) for state, weight in zip(states, weights, strict=True)
        )
        for name in states[0]
    }


def crop_and_flip(x, generator):
    """Flip random images and shift the whole batch by up to four pixels."""
    flip = (torch.rand(len(x), generator=generator) < 0.5).to(x.device)
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    top, left = torch.randint(0, 9, (2,), generator=generator).tolist()
    height, width = x.shape[2:]
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    return padded[:, :, top : top + height, left : left + width]


class Federation:
    """Clients with their data, one model that is reused for all of them, and the test set."""

    def __init__(
        self, model, train, test, parts, rate, seed, stream=0, device="cpu", batch_size=32
    ):
        self.model = model.to(device)
        self.x = train.x.to(device)
        self.y = train.y.to(device)
        self.augment = train.augment
        self.test = test
        self.parts = {n: torch.tensor(images, dtype=torch.long) for n, images in parts.items()}
        self.rate = rate
        self.seed = seed * 100 + stream
        self.device = device
        self.batch_size = batch_size

    def state(self):
        return {name: value.detach().clone() for name, value in self.model.state_dict().items()}

    def train_client(self, start, client, first_epoch, epochs):
        """Run SGD on the data of one client, starting from the model `start`."""
        self.model.load_state_dict(start)
        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.rate)
        images = self.parts[client]
        for epoch in range(first_epoch, first_epoch + epochs):
            generator = torch.Generator()
            generator.manual_seed((self.seed * 1000 + client) * 100000 + epoch)
            order = images[torch.randperm(len(images), generator=generator)]
            for batch in order.split(self.batch_size):
                x = self.x[batch]
                if self.augment:
                    x = crop_and_flip(x, generator)
                loss = F.cross_entropy(self.model(x), self.y[batch])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return self.state()

    @torch.no_grad()
    def accuracy(self, state):
        self.model.load_state_dict(state)
        self.model.eval()
        correct = 0
        batches = zip(self.test.x.split(TEST_BATCH), self.test.y.split(TEST_BATCH), strict=True)
        for x, y in batches:
            predicted = self.model(x.to(self.device)).argmax(1)
            correct += int((predicted == y.to(self.device)).sum())
        return correct / len(self.test.y)

    def run(self, groups, interval, averages, epochs, log=None):
        """Train and return the accuracy before training and after every cloud visit.

        Models are averaged every `interval` local epochs, `averages` - 1 times inside the groups
        and then once at the cloud. With averages=1 this is the relay and the groups do not matter.
        """
        weight = {n: len(images) for n, images in self.parts.items()}
        cycle = interval * averages
        model = self.state()
        history = [self.accuracy(model)]
        for start in range(0, epochs, cycle):
            group_models = []
            for members in groups:
                group_model = model
                for first_epoch in range(start, start + cycle, interval):
                    trained = [
                        self.train_client(group_model, n, first_epoch, interval) for n in members
                    ]
                    group_model = average(trained, [weight[n] for n in members])
                group_models.append(group_model)
            model = average(group_models, [sum(weight[n] for n in members) for members in groups])
            history.append(self.accuracy(model))
            if log:
                log(f"epoch {start + cycle}: accuracy {history[-1]:.4f}")
        return history
