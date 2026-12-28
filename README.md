# evalgate

A command line tool and GitHub Action that decides whether a prompt or model change made your LLM app worse, using paired statistics instead of a raw score difference.

Suppose a candidate prompt scores 3 points lower than the baseline on 50 examples. That can easily happen when nothing changed, because a few answers flip between runs. Many teams still block or ship on that number. evalgate answers with one of three verdicts:

| Verdict | Meaning | Exit code |
|---|---|---:|
| PASS | The confidence interval rules out a regression as large as your margin | 0 |
| FAIL | A regression is statistically significant | 1 |
| INCONCLUSIVE | The eval set is too small or too noisy to say either | 2 |
| (error) | Bad input, such as mismatched ids | 3 |

## Does it work?

`experiments/simulate.py` draws synthetic eval sets with a known true change and counts how often each rule blocks it. The naive rule is "fail if the mean drops by more than 2 points". evalgate runs with its default alpha (0.05) and margin (2 points), and 2000 resamples for numeric metrics instead of the default 5000 to save time.

| Metric | Examples | False alarms: naive | False alarms: evalgate | 5-point drop caught: naive | 5-point drop caught: evalgate | 10-point drop caught: naive | 10-point drop caught: evalgate |
|---|---:|---:|---:|---:|---:|---:|---:|
| binary | 50 | 28.5% | 0.7% | 62.1% | 6.3% | 85.9% | 21.2% |
| binary | 100 | 25.6% | 1.4% | 71.6% | 13.7% | 94.5% | 44.0% |
| binary | 200 | 20.4% | 1.7% | 81.1% | 30.5% | 98.7% | 78.8% |
| binary | 500 | 11.7% | 2.1% | 93.3% | 67.8% | 100.0% | 99.4% |
| binary | 1000 | 4.2% | 1.7% | 98.2% | 93.1% | 100.0% | 100.0% |
| numeric | 50 | 29.6% | 6.8% | 79.1% | 34.7% | 98.8% | 75.7% |
| numeric | 100 | 21.9% | 4.1% | 88.0% | 51.6% | 99.7% | 95.0% |
| numeric | 200 | 13.6% | 4.2% | 94.8% | 77.6% | 100.0% | 100.0% |
| numeric | 500 | 3.3% | 3.4% | 100.0% | 99.2% | 100.0% | 100.0% |

"Caught" means the rule said FAIL. Binary rows use 5000 runs per cell and numeric rows use 1000. The seed is fixed.

![False alarms and detection by eval-set size](experiments/results/simulation.png)

The figure shows the binary (pass/fail) cells.

What this shows:

- **Fewer false alarms on pass/fail metrics.** With 100 examples and no true change, the naive rule blocked 25.6% of runs and evalgate failed 1.4%.
- **This costs detection.** In every cell with a real drop, the naive rule blocks at least as often, usually more. With 200 examples and a true 5-point drop, evalgate says FAIL in 30.5% of runs, against 81.1% for the naive rule. Most of the rest are INCONCLUSIVE, which also stops the pipeline by default.
- **INCONCLUSIVE is the usual answer on small sets.** Even with 1000 examples and no true change, evalgate returned PASS in only 36.7% of runs with this margin. If you need clear answers, collect more examples or accept a wider margin.
- **Skewed numeric metrics are weaker.** The numeric cells use strongly skewed differences on purpose. evalgate failed 6.8% of unchanged runs at 50 examples and 3.4% at 500, above the 2.5% expected for one direction. The sign-flip test assumes symmetric differences, and that assumption is broken here. At 500 examples evalgate had no false-alarm advantage over the naive rule (3.3%).

All 36 cells, including a true 2-point drop, are in [`simulation.csv`](experiments/results/simulation.csv). `python experiments/simulate.py` regenerates them.

## Quickstart

Needs Python 3.11 or newer. The runtime dependencies are numpy and scipy.

```bash
pip install .
evalgate compare examples/baseline.jsonl examples/candidate_worse.jsonl \
  --config examples/evalgate.toml --html report.html
```

The files in `examples/` are synthetic. Each line is one scored example:

```json
{"id": "q-17", "metrics": {"correct": 1, "quality": 0.82}, "slices": {"topic": "refunds"}}
```

Both files must contain the same ids. For repeated trials, write several rows with the same id and a different `trial` value.

`--markdown`, `--json` and `--html` write reports. `--allow-inconclusive` turns exit code 2 into 0.

### Config

TOML works out of the box. YAML needs `pip install ".[yaml]"`.

```toml
alpha = 0.05
margin = 0.02          # largest regression you can accept
slices = ["topic"]

[[metrics]]
name = "correct"

[[metrics]]
name = "latency_s"
higher_is_better = false
margin = 0.1
gate = false           # report it, but do not block on it
```

Without a config, every metric in the file is gated with higher taken as better.

### How many examples do I need?

```bash
evalgate power --effect 0.05 --discordant 0.20
# About 658 paired examples are needed to detect a true drop of 0.05 with 80% power (alpha 0.05).
```

`--discordant` is the share of examples whose pass/fail outcome flips between versions. For numeric metrics, use `--sd` with the standard deviation of per-example differences.

## GitHub Action

```yaml
- uses: actions/checkout@v4
- run: python run_evals.py --out candidate.jsonl   # your own eval script
- uses: datrisaladi/evalgate@main
  with:
    baseline: evals/baseline.jsonl
    candidate: candidate.jsonl
    config: evals/evalgate.toml
```

The report goes to the job summary, and Markdown, JSON and HTML copies go to `evalgate-report/`. The verdict is available as the `verdict` output.

## How it decides

```mermaid
flowchart TD
    A[baseline.jsonl and candidate.jsonl] --> B{Same ids, no duplicates?}
    B -- no --> E[Error, exit 3]
    B -- yes --> C{Metric type}
    C -- "0/1, one trial" --> D[Exact McNemar test<br/>Bonett-Price interval]
    C -- "numeric or repeated trials" --> F[Sign-flip permutation test<br/>bootstrap over examples]
    D --> G[Holm correction across gated metrics]
    F --> G
    G --> H{Interval above -margin<br/>and enough examples?}
    H -- yes --> P[PASS]
    H -- no --> I{Significant regression?}
    I -- yes --> X[FAIL]
    I -- no --> Q[INCONCLUSIVE]
```

- Trials are averaged per example and whole examples are resampled, so 20 trials of 25 examples count as 25 examples, not 500.
- Binary metrics use an adjusted interval instead of a bootstrap. When no answer flips, a bootstrap interval has zero width and would pass a tiny eval set. With repeated trials, the wider of the bootstrap and a Bonett-Price style interval is used.
- Holm correction applies to FAIL, because any one metric can block. PASS needs every gated metric to pass, so it needs no correction.
- A significant drop that is clearly smaller than the margin is a PASS.
- Any gated FAIL makes the overall verdict FAIL. Otherwise any INCONCLUSIVE makes it INCONCLUSIVE.

## Limitations

- The simulation is synthetic and covers one metric at a time. It does not test slices, repeated trials or Holm correction across several metrics.
- The percentile bootstrap can be too narrow on small or skewed samples, so treat numeric results on skewed metrics with care. If a numeric metric is identical on every example, the interval has zero width and evalgate returns PASS from `min_examples` (default 20) upwards.
- Examples are assumed independent. Near-duplicate prompts make the results look more certain than they are.
- evalgate cannot tell whether your metric or LLM judge is any good. It only measures whether the score moved.
- Slices are informational by default. Use `--slice language --gate-slices` or set
  `slices = ["language"]` and `gate_slices = true` at the top of the config to require
  every observed language to pass. Choose the groups before examining results.
  All gated metrics and their gated groups share one Holm correction for failures.
  Groups below `min_examples` cannot pass. Missing labels are an input error.
  Only groups in the input are tested. A language absent from both files is invisible.
- Re-running until you get a PASS defeats the error rates.

## Development

```bash
pip install -e ".[dev,experiments]"
pytest
python experiments/simulate.py   # several minutes; rewrites experiments/results/
```

## References

- Q. McNemar (1947), "Note on the sampling error of the difference between correlated proportions or percentages", *Psychometrika*.
- S. Holm (1979), "A simple sequentially rejective multiple test procedure", *Scandinavian Journal of Statistics*.
- D. G. Bonett and R. M. Price (2012), "Adjusted Wald confidence interval for a difference of binomial proportions based on paired data", *Journal of Educational and Behavioral Statistics*.

MIT licence. Written by Datri Saranya Saladi.
