"""Render policy-seed variability and task failure counts from recomputed results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.analysis.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white", "svg.hashsalt": "pi05-libero-repeats-v2"})
    labels = ["Spatial", "Object", "Goal", "LIBERO-10"]
    figure, axis = plt.subplots(figsize=(10.8, 5.6))
    positions = np.arange(4)
    for seed, offset in enumerate([-.12, 0, .12]):
        axis.scatter(positions + offset, [row["rates_percent"][seed] for row in data["suites"]],
                     color="#7496bd", alpha=.75, s=38, zorder=3, label="Individual policy-seed runs" if seed == 0 else None)
    means = [row["mean_percent"] for row in data["suites"]]
    deviations = [row["sample_std_pp"] for row in data["suites"]]
    axis.errorbar(positions, means, yerr=deviations, fmt="o", capsize=7, color="#205c91", markersize=8,
                  linewidth=2, zorder=4, label="Three-run mean +/- sample SD")
    reference = [row["official_percent"] for row in data["suites"]]
    axis.scatter(positions + .24, reference, marker="D", color="#d18a29", s=60, zorder=5, label="Official reference")
    for index, row in enumerate(data["suites"]):
        axis.annotate("%.2f +/- %.2f" % (row["mean_percent"], row["sample_std_pp"]),
                      (index, means[index] - deviations[index] - .55), ha="center", va="top", fontsize=10, color="#205c91")
        axis.annotate("%.1f" % reference[index], (index + .24, reference[index] + .17),
                      ha="center", color="#a06917", fontsize=10)
    axis.set_xticks(positions, labels)
    axis.set_xlim(-.45, 3.65)
    axis.set_ylim(89.2, 100.2)
    axis.set_ylabel("Task success rate (%)")
    axis.set_title("pi05 LIBERO: three policy-seed repeats vs. the official reference", pad=42)
    axis.grid(axis="y", alpha=.18)
    axis.legend(loc="upper center", bbox_to_anchor=(.5, 1.12), ncol=3, frameon=False, fontsize=9)
    figure.subplots_adjust(left=.09, right=.97, top=.79, bottom=.20)
    figure.text(.09, .065, "Shared 50 initial states/task; client seed 7; policy seeds 0/1/2; k=5. Seed 0 is historical.", fontsize=10)
    figure.text(.09, .025, "Error bars show sample standard deviation across three runs, not confidence intervals. Y-axis starts at 89.2%.", fontsize=9, color="#596979")
    for extension in ["png", "svg"]:
        figure.savefig(args.output / ("repeat_accuracy." + extension), dpi=180)
    plt.close(figure)

    names = {
        ("libero_goal", 9): "Wine bottle -> rack", ("libero_goal", 3): "Open top drawer + bowl",
        ("libero_goal", 0): "Open middle drawer", ("libero_goal", 6): "Cream cheese -> bowl",
        ("libero_goal", 1): "Bowl -> stove", ("libero_10", 8): "Both moka pots -> stove",
        ("libero_10", 0): "Soup + tomato -> basket", ("libero_10", 6): "Mug + pudding placement",
        ("libero_10", 9): "Mug -> microwave + close", ("libero_10", 2): "Turn on stove + moka pot"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for axis, suite, title, color in zip(axes, ["libero_goal", "libero_10"], ["Goal", "LIBERO-10"], ["#297f77", "#416da0"]):
        rows = sorted([row for row in data["tasks"] if row["suite"] == suite], key=lambda row: -row["failures"])[:5]
        values = [row["failures"] for row in rows]
        axis.barh(range(5), values, color=color, height=.63)
        axis.set_yticks(range(5), [names[suite, row["task_id"]] for row in rows])
        axis.invert_yaxis()
        axis.set_xlim(0, max(values) * 1.25)
        axis.set_xlabel("Failures across three runs (150 episodes/task)")
        axis.set_title("Most frequent failures: " + title, loc="left", fontsize=12)
        for index, value in enumerate(values):
            axis.text(value + max(values) * .025, index, str(value), va="center", fontsize=11)
        axis.grid(axis="x", alpha=.12)
        axis.set_axisbelow(True)
    figure.tight_layout(rect=(0, .12, 1, 1), w_pad=3)
    figure.text(.04, .055, "Goal: the first two tasks account for 24/48 failures. LIBERO-10: the moka task accounts for 66/115 failures.", fontsize=10)
    figure.text(.04, .015, "Counts locate difficult tasks; they do not identify the physical cause of a failure. Panels use separate x-axis ranges.", fontsize=9, color="#596979")
    for extension in ["png", "svg"]:
        figure.savefig(args.output / ("repeat_failures." + extension), dpi=180)
    plt.close(figure)
    print(json.dumps({"figures": 4, "matplotlib": matplotlib.__version__, "numpy": np.__version__}))


if __name__ == "__main__":
    main()
