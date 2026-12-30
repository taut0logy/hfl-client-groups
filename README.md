# When Is Client Grouping Worthwhile in Hierarchical Federated Learning? A Network-Cost Analysis

Code and data for the paper of the same name.

In hierarchical federated learning, clients average their models close by several times before they
send anything to the cloud. This repository compares three ways to schedule these averages by the
traffic that training needs to reach a target accuracy:

| Schedule | Where the models are averaged | Price of m averages |
|---|---|---|
| Relay | Always at the cloud. Sites on the way only add models up. | m R |
| Groups | m - 1 times inside client groups, then once at the cloud | R + (m - 1) A |
| Full aggregation at the edge | m - 1 times over all clients at sites that exchange models, then once at the cloud | R + (m - 1) F |

R is the price of a cloud visit, A that of a round of group averages, and F that of one average over
all clients nearby.

## Installation

The code needs Python 3.12 or newer.

    pip install -e ".[dev]"
    pytest

## Choosing a schedule

`choose` is Algorithm 1 of the paper. It takes the test accuracies of two training runs, one value
before training and one after every cloud visit, and the three prices:

```python
from hflgroups.schedules import choose

relay = [0.10, 0.42, 0.55, 0.61, 0.64, 0.67, 0.69, 0.70, 0.71]
grouped = [0.10, 0.62, 0.70]

choice = choose(relay, grouped, target=0.7, m=4, R=6.0, A=1.0, F=1.2)
print(choice.schedule, round(choice.cost_groups, 2))  # groups 0.43
```

The grouped schedule reaches the target for 43% of the traffic of the relay. Leave `F` out if the
sites cannot exchange models.

## Results of the paper

These commands use the stored training runs, so nothing is trained:

| Command | Result | Time |
|---|---|---|
| `python tables.py` | Tables I to VI | 5 s |
| `python text_numbers.py` | Other numbers in the text of Section V, by subsection | 20 s |
| `python figures.py` | Figures 2 to 4, written to `figures/` | 10 s |

The prices and transfer times behind them are stored too, and can be computed again:

| Command | Result | Time |
|---|---|---|
| `python compute_prices.py` | `results/prices.json`, 48 deployments with 30 clients | 6 min |
| `python compute_prices.py --ninety` | `results/prices_ninety.json`, 12 deployments with 90 clients | 8 min |
| `sudo python3 emulate.py uunet Frankfurt --out times.json` | One of the 16 files in `results/emulation/` | 2 min |

Times are for a PC with eight processors. `compute_prices.py` uses four processes. `emulate.py`
builds the network from Linux namespaces and needs root and iproute2. `--self-test` checks it on a
small network first.

## Training

    python train.py --task fmnist --split dirichlet --seed 6 --interval 5
    python train.py --task fmnist --split dirichlet --seed 6 --interval 5 --averages 4 \
        --groups groups/common.json

The first command trains the relay (5, 1), the second the grouped schedule (20, 4). Two runs with
the same seed and stream use the same mini-batches in the same order and differ only in where the
models are averaged.

| `--task` | Data | Model | Trained on |
|---|---|---|---|
| `fmnist` | Fashion-MNIST | LeNet-5 | CPU |
| `femnist` | FEMNIST, one writer per client | CNN of LEAF | CPU |
| `cifar10` | CIFAR-10 | CNN of FedAvg | CPU |
| `cifar100` | CIFAR-100 | ResNet-18 with group normalization | One T4 GPU |

Datasets are downloaded to `data/` when they are first used. Set `HFL_DATA` to use another folder.

`python reproduce.py --list` numbers the stored runs, and `python reproduce.py 0 --visits 2` trains
run 0 again up to the second cloud visit and prints both accuracies. A run repeats exactly on the
same machine with the same number of threads. Other processors, thread counts and library versions
round differently, and training amplifies the differences. The first cloud visit of run 283, for
example, ended between 0.639 and 0.645 on two machines.

## Data

`results/runs.jsonl` holds one training run per line:

| Field | Meaning |
|---|---|
| `task`, `split`, `seed`, `clients` | Learning task and how its data is divided among the clients. The seed also sets the initial model. |
| `stream` | Sequence of mini-batches |
| `rate` | Learning rate |
| `interval`, `averages` | Local epochs between two averages, and averages per cloud visit |
| `groups` | Client groups, a file in `groups/` or an entry of `groups/planned.json`. Empty for the relay. |
| `accuracy` | Test accuracy before training and after every cloud visit |

`results/prices.json` holds the prices of 48 deployments: four networks, four cloud locations and
three price factors.

| Field | Meaning |
|---|---|
| `R`, `R_unlimited` | Cloud visit if a site adds up at most ten models, or any number |
| `A_common`, `A_planned` | Round of averages in the common groups, or in the cheapest three groups of ten |
| `exchange_common` | R, F and A if sites exchange models. F uses the sites of the common groups. |
| `exchange_planned` | The same with the planned groups and the cheapest sites for R and F |
| `exchange_extra_hop` | The same if R and F may also collect at the sites of the planned groups |
| `plans` | A without and with exchange for all groups of the experiments |

`groups/planned.json` contains the groups that were planned for every network: by location, by SHARE
and by ShapeFL. The two planners were run separately and their code is not part of this repository.
`emulation/` has the links and transfer trees that `emulate.py` measures.

One result needs runs that are not included. In the registered test at learning rate 0.1, both sides
could also start local training from a relaxed point, as in FedInit. Five of nine partitions passed.
With the runs stored here, three do.

## Layout

| Path | Content |
|---|---|
| `hflgroups/network.py` | Operator networks, client locations and distances |
| `hflgroups/prices.py` | Lowest prices R, A and F, from integer programs |
| `hflgroups/schedules.py` | Visits to a target, break-even price and time, Algorithm 1 |
| `hflgroups/data.py`, `models.py`, `training.py` | Datasets and splits, models, federated training |
| `hflgroups/evaluation.py` | Measures behind the tables, figures and text |
| `topologies/` | Four networks of the [Internet Topology Zoo](http://www.topology-zoo.org/) |

## License

The code is available under the MIT license, see `LICENSE`. The network files in `topologies/` come
from the Internet Topology Zoo and are not covered by it.
