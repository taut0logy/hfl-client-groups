"""Train one schedule and store its accuracy at every cloud visit.

    # relay (5, 1)
    python train.py --task fmnist --split dirichlet --seed 6 --interval 5
    # groups (20, 4)
    python train.py --task fmnist --split dirichlet --seed 6 --interval 5 --averages 4 \\
        --groups groups/common.json
"""

import argparse
import json
from pathlib import Path

import torch

from hflgroups import data, models
from hflgroups.evaluation import EPOCHS, LEARNING_RATE
from hflgroups.training import Federation


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--task", choices=LEARNING_RATE, required=True)
    add(
        "--split",
        choices=["dirichlet", "shards"],
        default="dirichlet",
        help="ignored for FEMNIST, where every client holds the images of one writer",
    )
    add("--seed", type=int, required=True, help="data partition and initial model")
    add("--stream", type=int, default=0, help="sequence of mini-batches")
    add("--clients", type=int, default=30)
    add("--interval", type=int, required=True, help="local epochs between two averages (tau)")
    add("--averages", type=int, default=1, help="averages per cloud visit (m); 1 is the relay")
    add("--groups", type=Path, help="JSON file with one list of clients per group")
    add("--epochs", type=int, default=EPOCHS)
    add("--rate", type=float, help="learning rate (default: the value used in the paper)")
    add("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add("--out", type=Path, help="JSON file for the accuracies")
    args = parser.parse_args()

    if args.epochs % (args.interval * args.averages):
        parser.error("--epochs must be a multiple of interval x averages")
    if args.averages > 1 and not args.groups:
        parser.error("--averages above 1 needs --groups")
    return args


def main():
    args = parse_args()
    everybody = list(range(args.clients))
    groups = json.loads(args.groups.read_text()) if args.averages > 1 else [everybody]
    if sorted(client for group in groups for client in group) != everybody:
        raise SystemExit("--groups must contain every client exactly once")

    train, test, parts = data.load(args.task, args.split, args.clients, args.seed)
    federation = Federation(
        models.build(args.task, args.seed),
        train,
        test,
        parts,
        args.rate or LEARNING_RATE[args.task],
        args.seed,
        args.stream,
        args.device,
    )
    history = federation.run(
        groups,
        args.interval,
        args.averages,
        args.epochs,
        log=lambda line: print(line, flush=True),
    )
    if args.out:
        result = {"interval": args.interval, "averages": args.averages, "accuracy": history}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
