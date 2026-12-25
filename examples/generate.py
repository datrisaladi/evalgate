"""Writes the SYNTHETIC example files. No model was called to make these numbers."""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TOPICS = ["billing", "refunds", "shipping", "account"]


def write(name, rows):
    with open(HERE / name, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def rows(correct, quality, latency):
    return [{"id": f"synthetic-{i:04d}", "slices": {"topic": TOPICS[i % 4]},
             "metrics": {"correct": int(correct[i]), "quality": round(float(quality[i]), 3),
                         "latency_s": round(float(latency[i]), 3)}} for i in range(len(correct))]


def flip(rng, base, p_loss, p_win):
    u = rng.random(base.size)
    return np.where(base == 1, u >= p_loss, u < p_win).astype(int)


def main():
    rng = np.random.default_rng(7)
    n = 400
    base = (rng.random(n) < 0.8).astype(int)
    quality = np.clip(rng.normal(0.72, 0.15, n), 0, 1)
    latency = rng.lognormal(0.2, 0.3, n)
    write("baseline.jsonl", rows(base, quality, latency))
    # Truly worse on accuracy, mostly on refunds.
    p_loss = np.where(np.arange(n) % 4 == 1, 0.35, 0.06)
    write("candidate_worse.jsonl", rows(flip(rng, base, p_loss, 0.1),
          np.clip(quality + rng.normal(-0.02, 0.06, n), 0, 1), latency * rng.lognormal(0, 0.05, n)))
    # Close to neutral, with few flips.
    write("candidate_neutral.jsonl", rows(flip(rng, base, 0.005, 0.02),
          np.clip(quality + rng.normal(0.0, 0.05, n), 0, 1), latency * rng.lognormal(0, 0.05, n)))
    # The first 40 examples only: the size many teams start with.
    small = rows(base, quality, latency)[:40]
    write("small_baseline.jsonl", small)
    write("small_candidate.jsonl", rows(flip(rng, base, 0.15, 0.3), quality, latency)[:40])
    # Repeated trials per example.
    for name, shift in (("trials_baseline.jsonl", 0.0), ("trials_candidate.jsonl", -0.08)):
        p = np.random.default_rng(11).beta(4, 1.2, 120)
        write(name, [{"id": f"synthetic-{i:04d}", "trial": t,
                      "metrics": {"correct": int(rng.random() < p[i] + shift)}}
                     for i in range(120) for t in range(5)])


if __name__ == "__main__":
    main()
