"""Train a stored run again and compare the accuracies.

    python reproduce.py --list          # number and settings of every run
    python reproduce.py 0               # train run 0 again
    python reproduce.py 0 --visits 2    # stop at the second cloud visit

A run repeats exactly on the same machine with the same number of threads. Other processors, thread
counts and library versions round differently, and training amplifies the differences. The first
cloud visit of run 283, for example, ended between 0.639 and 0.645 on two machines.
"""

import argparse
import json

import torch

from hflgroups import data, models
from hflgroups.evaluation import ROOT, load_groups
from hflgroups.training import Federation


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=int, nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--visits", type=int, help="stop after this many cloud visits")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    lines = (ROOT / "results/runs.jsonl").read_text().splitlines()
    runs = [json.loads(line) for line in lines]
    if args.list or args.run is None:
        for number, run in enumerate(runs):
            settings = (f"{name}={value}" for name, value in run.items() if name != "accuracy")
            print(number, *settings)
        return

    run = runs[args.run]
    stored = run["accuracy"]
    visits = min(args.visits or len(stored) - 1, len(stored) - 1)
    cycle = run["interval"] * run["averages"]
    groups = load_groups(run["groups"]) if run["groups"] else [list(range(run["clients"]))]

    torch.set_num_threads(args.threads)
    train, test, parts = data.load(run["task"], run["split"], run["clients"], run["seed"])
    federation = Federation(
        models.build(run["task"], run["seed"]),
        train,
        test,
        parts,
        run["rate"],
        run["seed"],
        run["stream"],
        args.device,
    )
    history = federation.run(groups, run["interval"], run["averages"], visits * cycle)
    for visit, (new, old) in enumerate(zip(history, stored, strict=False)):
        epoch = visit * cycle
        print(
            f"visit {visit:3d}, epoch {epoch:3d}: {new:.4f}, stored {old:.4f}, "
            f"difference {new - old:+.4f}"
        )


if __name__ == "__main__":
    main()
