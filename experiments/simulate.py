"""Monte Carlo check of evalgate against a naive "mean dropped by over 2 points" rule.

Every run draws a fresh synthetic eval set and applies the same functions the CLI uses.
Settings were fixed before running: alpha 0.05, margin 0.02, seed 20260101.
Each cell has its own seed, so adding or removing sizes does not change the others.
"""

import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

from evalgate.stats import (bootstrap_ci, decide, mcnemar_exact, paired_binary_ci,
                            permutation_test)

SEED, ALPHA, MARGIN = 20260101, 0.05, 0.02
SIZES = {"binary": [50, 100, 200, 500, 1000], "numeric": [50, 100, 200, 500]}
RUNS = {"binary": 5000, "numeric": 1000}
DROPS = [0.0, 0.02, 0.05, 0.10]
FLIP = 0.075          # P(wrong -> right) in every cell; P(right -> wrong) = FLIP + drop
NUMERIC_SD = 0.25     # sd of per-example score differences
RESAMPLES = 2000
# Not run, to keep the runtime down.
SKIP = {("numeric", 500, 0.02), ("numeric", 500, 0.05), ("numeric", 500, 0.10)}
OUT = Path(__file__).parent / "results"


def binary_run(rng, n, drop):
    losses, wins, _ = rng.multinomial(n, [FLIP + drop, FLIP, 1 - 2 * FLIP - drop])
    diff = (wins - losses) / n
    low, _ = paired_binary_ci(losses, wins, n, ALPHA)
    return diff, low, mcnemar_exact(losses, wins)


def numeric_run(rng, n, drop):
    # Skewed (centred exponential) differences, so normality is not assumed.
    d = NUMERIC_SD * (rng.exponential(size=n) - 1) - drop
    low, _ = bootstrap_ci(d, ALPHA, RESAMPLES, rng)
    return d.mean(), low, permutation_test(d, RESAMPLES, rng)


def main():
    rows = []
    for k, (kind, run) in enumerate((("binary", binary_run), ("numeric", numeric_run))):
        for n in SIZES[kind]:
            for j, drop in enumerate(DROPS):
                if (kind, n, drop) in SKIP:
                    continue
                start = time.time()
                rng = np.random.default_rng([SEED, k, n, j])
                counts = {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0}
                naive = 0
                for _ in range(RUNS[kind]):
                    diff, low, p = run(rng, n, drop)
                    counts[decide(diff, low, p, MARGIN, ALPHA, n, 20)] += 1
                    naive += int(diff < -MARGIN - 1e-12)
                r = RUNS[kind]
                rows.append({"metric": kind, "n": n, "true_drop": drop, "runs": r,
                             "naive_fail": naive / r, "evalgate_fail": counts["FAIL"] / r,
                             "evalgate_inconclusive": counts["INCONCLUSIVE"] / r,
                             "evalgate_pass": counts["PASS"] / r})
                print(rows[-1], f"{time.time() - start:.1f}s", flush=True)
    save(rows)
    plot(rows)


def save(rows):
    OUT.mkdir(exist_ok=True)
    settings = {"seed": SEED, "alpha": ALPHA, "margin": MARGIN, "flip": FLIP,
                "numeric_sd": NUMERIC_SD, "resamples": RESAMPLES}
    (OUT / "simulation.json").write_text(json.dumps({"settings": settings, "cells": rows}, indent=2) + "\n")
    with open(OUT / "simulation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, drop, title in zip(axes, (0.0, 0.05, 0.10),
                               ("No true change: false alarms", "True 5-point drop: detection",
                                "True 10-point drop: detection")):
        cells = [r for r in rows if r["metric"] == "binary" and r["true_drop"] == drop]
        for key, label, colour, marker in (("naive_fail", "Naive 2-point rule", "#c2571a", "s"),
                                           ("evalgate_fail", "evalgate FAIL", "#1f5fa8", "o")):
            ax.plot([r["n"] for r in cells], [100 * r[key] for r in cells], color=colour,
                    marker=marker, label=label)
        ax.set_xscale("log")
        ax.set_xticks(SIZES["binary"], [str(n) for n in SIZES["binary"]])
        ax.minorticks_off()
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Eval-set size")
        ax.set_ylim(-3, 103)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Runs that block the change (%)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "simulation.png", dpi=150)


if __name__ == "__main__":
    main()
