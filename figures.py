"""Draw the result figures of the paper into figures/."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from hflgroups.evaluation import (
    AVERAGES,
    EPOCHS,
    GROUPS,
    INTERVALS,
    PARTITIONS,
    RELAY,
    ROOT,
    STREAMS,
    TASKS,
    accuracy,
    bill,
    geometric_mean,
    plan_results,
    price,
    proposition,
    share,
    visits,
)

INK = "#191919"
SOFT = "#666666"
GRID = "#e4e4e4"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "font.size": 8,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
    }
)


def save(fig, name):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def curves():
    """Accuracy against local epochs and against traffic at the median price ratio."""
    q = np.median(price("R") / price("A_common"))
    schedules = [
        ("relay (5, 1)", 5, 1, INK, "-"),
        ("groups (20, 4)", 5, AVERAGES, "#00976c", (0, (5, 1.5))),
        ("relay (10, 1), double interval", 10, 1, "#d9591b", (0, (1.2, 1.2))),
    ]
    panels = {
        "fmnist": ("(a) Fashion-MNIST, LeNet-5", (0.60, 0.84)),
        "femnist": ("(b) FEMNIST, CNN", (0.35, 0.75)),
        "cifar10": ("(c) CIFAR-10, CNN", (0.35, 0.69)),
        "cifar100": ("(d) CIFAR-100, ResNet-18", (0.10, 0.38)),
    }

    fig, axes = plt.subplots(2, len(panels), figsize=(7.1, 2.65), sharey="col")
    for (top, bottom), (task, (title, limits)) in zip(axes.T, panels.items(), strict=True):
        for label, interval, averages, color, style in schedules:
            runs = [
                accuracy(task, partition, stream, interval, averages)
                for partition in PARTITIONS[task]
                for stream in STREAMS
            ]
            mean = np.mean(runs, 0)
            visit = np.arange(len(mean))
            look = {"color": color, "ls": style, "lw": 1.3, "label": label}
            top.plot(visit * interval * averages, mean, **look)
            bottom.plot(visit * bill(1, 1 / q, averages), mean, **look)
        top.set(xlim=(0, EPOCHS), xticks=(0, 240, 480), xlabel="Local epochs per client")
        top.set_ylim(limits)
        bottom.set(xlim=(0, 96), xticks=(0, 48, 96))
        bottom.set_xlabel(f"Upload cost (units of $R$)\n{title}", linespacing=1.7)
    for ax in axes.flat:
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        ax.grid(axis="y", color=GRID, lw=0.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test accuracy")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02)
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.8, w_pad=0.6)
    save(fig, "curves")


def cost_against_price():
    """Cost of the grouped schedules relative to the relay as the price ratio grows."""
    look = {
        "fmnist": {"color": "#257de0", "ls": "-", "lw": 1.6, "zorder": 3},
        "femnist": {"color": "#f47230", "ls": (0, (5, 1.5)), "lw": 1.6, "zorder": 3},
        "cifar10": {"color": "#00b894", "ls": (0, (1.2, 1.2)), "lw": 1.6, "zorder": 3},
        "cifar100": {"color": "#7a3fb8", "ls": "-", "lw": 1.1, "zorder": 2.9},
    }
    phi = {
        task: np.array(
            [
                share(visits(task, partition, interval), GROUPS, RELAY)
                for interval in INTERVALS
                for partition in PARTITIONS[task]
            ]
        )
        for task in TASKS
    }
    everything = np.concatenate(list(phi.values()))
    q = np.geomspace(1, 100, 300)
    visit_price = bill(1, 1 / q)

    fig, ax = plt.subplots(figsize=(3.45, 1.66))
    ax.fill_between(
        q,
        everything.min() * visit_price,
        everything.max() * visit_price,
        color="#ececec",
        lw=0,
        label="range over partitions",
    )
    for task, title in TASKS.items():
        ax.plot(q, geometric_mean(phi[task]) * visit_price, label=title, **look[task])
    ax.plot(q, visit_price / AVERAGES, color=INK, lw=0.7, label=r"ideal, $\varphi = 1/4$")
    ax.axhline(1, color=SOFT, lw=1, ls=(0, (6, 4)))
    ax.text(98, 1.02, "relay", ha="right", va="bottom", color=SOFT)

    ratios = price("R") / price("A_common")
    ax.plot(ratios, np.full(len(ratios), 0.045), "|", color=INK, ms=5, mew=0.6)
    ax.text(98, 0.11, "the 48 scenarios", ha="right", va="bottom", color=SOFT, fontsize=7)

    ax.set(xscale="log", xlim=(1, 100), ylim=(0, 1.3))
    ax.set_xlabel("Price ratio $q$ (cloud / group aggregation)")
    ax.set_ylabel("Cost relative to the relay")
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks, map(str, ticks))
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.5)
    handles, labels = ax.get_legend_handles_labels()
    # The legend is filled by columns: the tasks first, then the ideal curve and the range.
    order = [1, 4, 2, 5, 3, 0]
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.46, -0.27),
        ncol=3,
        fontsize=7,
        handlelength=2.2,
        labelspacing=0.25,
        columnspacing=1.2,
    )
    save(fig, "price")


def groups_or_everybody(tasks=("fmnist", "cifar10")):
    """Groups against averaging everybody nearby, one marker per network, partition and plan."""
    look = {
        "location": ("By location", "o", "#257de0"),
        "share": ("SHARE", "D", "#f47230"),
        "shapefl": ("ShapeFL", "^", "#00b894"),
    }
    note = {"va": "center", "fontsize": 7, "color": "#444444"}
    ratio = np.linspace(0.6, 1.75, 200)

    fig, axes = plt.subplots(
        1, len(tasks), figsize=(3.45, 1.62), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    for ax, letter, task in zip(axes, "ab", tasks, strict=True):
        results = plan_results(task)
        psi = geometric_mean([plan["psi"] for plan in results])
        ax.axhline(1, color=SOFT, lw=0.7, zorder=1)
        for planner, (label, marker, color) in look.items():
            plans = [plan for plan in results if plan["method"].startswith(planner)]
            ax.plot(
                [plan["ratio"] for plan in plans],
                [plan["cost"] for plan in plans],
                marker,
                ms=3.6,
                mfc=color,
                mec="white",
                mew=0.4,
                label=label,
                zorder=3,
            )
        ax.plot(
            ratio,
            proposition(psi, ratio),
            color=INK,
            lw=1.1,
            ls=(0, (4, 2)),
            label="Proposition 2",
            zorder=4,
        )
        ax.text(1.75, 1.33, "full aggregation\ncheaper", ha="right", **note)
        ax.text(0.64, 0.85, "groups\ncheaper", **note)
        ax.set(xlim=(0.6, 1.75), ylim=(0.74, 1.5))
        ax.set_xlabel(f"Relative price $F/A$\n({letter}) {TASKS[task]}", linespacing=1.7)
        ax.set_xticks([0.6, 1, 1.4], ["0.6", "1", "1.4"])
        ax.set_yticks([0.8, 1, 1.2, 1.4], ["0.8", "1", "1.2", "1.4"])
    axes[0].set_ylabel("Cost ratio, groups / full")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=4,
        fontsize=7,
        handletextpad=0.3,
        columnspacing=1.1,
        handlelength=1.8,
    )
    save(fig, "exchange")


if __name__ == "__main__":
    curves()
    cost_against_price()
    groups_or_everybody()
