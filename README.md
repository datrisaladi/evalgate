<div align="center">

# evalgate

**A command line tool and GitHub Action that checks whether a prompt or model change made your LLM app worse**

[![Follow @datrisaladi](https://img.shields.io/badge/Follow-@datrisaladi-181717?style=for-the-badge&logo=github)](https://github.com/datrisaladi)
[![Star this repo](https://img.shields.io/badge/Star-this%20repo-e3b341?style=for-the-badge&logo=github)](https://github.com/datrisaladi/evalgate)

[![CI](https://github.com/datrisaladi/evalgate/actions/workflows/ci.yml/badge.svg)](https://github.com/datrisaladi/evalgate/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[Results](#results) •
[How it works](#how-it-works) •
[Quick start](#quick-start) •
[Usage](#usage) •
[Limitations](#limitations)

<img src="experiments/results/simulation.png" width="85%" alt="Share of runs blocked by the naive 2-point rule and by evalgate at five eval-set sizes, for no true change, a 5-point drop and a 10-point drop">

</div>

## Overview

Suppose a candidate prompt scores 3 points lower than the baseline on 50 examples. That can easily happen when nothing changed, because a few answers flip between runs, yet many teams still block or ship on that number. evalgate compares the two versions example by example with paired statistics and answers with one of three verdicts.

| Verdict | Meaning | Exit code |
|---|---|---:|
| PASS | The confidence interval rules out a regression as large as your margin | 0 |
| FAIL | A regression is statistically significant | 1 |
| INCONCLUSIVE | The eval set is too small or too noisy to say either | 2 |
| (error) | Bad input, such as mismatched ids | 3 |

> **Bottom line:** in a simulation with 100 pass/fail examples and no true change, a "fail on a 2-point drop" rule blocked 25.6% of runs and evalgate failed 1.4%. The cost is detection: with 200 examples and a true 5-point drop, evalgate says FAIL in 30.5% of runs, against 81.1% for the simple rule.

## Results

[`experiments/simulate.py`](experiments/simulate.py) draws synthetic eval sets with a known true change and counts how often each rule blocks it. The naive rule is "fail if the mean drops by more than 2 points". evalgate runs with its default alpha (0.05) and margin (2 points), and 2000 resamples for numeric metrics instead of the default 5000 to save time.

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

"Caught" means the rule said FAIL. Binary rows use 5000 runs per cell and numeric rows use 1000. The seed is fixed. The figure at the top shows the binary (pass/fail) cells.

All 36 cells, including a true 2-point drop, are in [`simulation.csv`](experiments/results/simulation.csv).

### What the simulation shows

- **Fewer false alarms on pass/fail metrics.** The naive rule blocks 4.2% to 28.5% of unchanged runs, and evalgate fails 0.7% to 2.1%.
- **Lower detection.** In every cell with a real drop, the naive rule blocks at least as often as evalgate, and usually more. Most of the drops that evalgate does not call FAIL are INCONCLUSIVE, which also stops the pipeline by default.
- **INCONCLUSIVE is the usual answer on small sets.** Even with 1000 examples and no true change, evalgate returned PASS in only 36.7% of runs with this margin. If you need clear answers, collect more examples or accept a wider margin.
- **Skewed numeric metrics are weaker.** The numeric cells use strongly skewed differences on purpose. evalgate failed 6.8% of unchanged runs at 50 examples and 3.4% at 500, above the 2.5% expected for one direction. The sign-flip test assumes symmetric differences, and that assumption is broken here. At 500 examples evalgate had no false-alarm advantage over the naive rule (3.3%).

## How it works

```mermaid
flowchart TD
    A["baseline.jsonl and candidate.jsonl"] --> B{"Same ids, no duplicates?"}
    B -- no --> E["Error, exit 3"]
    B -- yes --> C{"Metric type"}
    C -- "0/1, one trial" --> D["Exact McNemar test<br/>Bonett-Price interval"]
    C -- "numeric or repeated trials" --> F["Sign-flip permutation test<br/>bootstrap over examples"]
    D --> G["Holm correction across gated metrics"]
    F --> G
    G --> H{"Interval above -margin<br/>and enough examples?"}
    H -- yes --> P["PASS"]
    H -- no --> I{"Significant regression?"}
    I -- yes --> X["FAIL"]
    I -- no --> Q["INCONCLUSIVE"]
```

1. **Pair the files:** both files must score the same example ids, and trials are averaged per example.
2. **Estimate the change:** each metric gets a mean difference, a confidence interval and a p-value from the test that fits its type.
3. **Correct for several metrics:** the p-values of all gated metrics are adjusted together with Holm's method.
4. **Decide:** any gated FAIL makes the overall verdict FAIL. Otherwise any INCONCLUSIVE makes it INCONCLUSIVE.

**Why these choices**

- **Whole examples are resampled:** 20 trials of 25 examples count as 25 examples, not 500.
- **An adjusted interval for pass/fail metrics:** when no answer flips, a bootstrap interval has zero width and would pass a tiny eval set. With repeated trials, the wider of the bootstrap and a Bonett-Price style interval is used.
- **Holm correction only for FAIL:** any one metric can block, so FAIL needs it. PASS needs every gated metric to pass, so it needs no correction.
- **A margin:** a significant drop that is clearly smaller than the margin is a PASS.

## Quick start

**You need:** Python 3.11 or newer. The runtime dependencies are numpy and scipy, and `pip` installs them.

Windows (PowerShell):

```powershell
git clone https://github.com/datrisaladi/evalgate.git
cd evalgate
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install .
evalgate compare examples/baseline.jsonl examples/candidate_worse.jsonl --config examples/evalgate.toml --html report.html
```

macOS/Linux:

```bash
git clone https://github.com/datrisaladi/evalgate.git
cd evalgate
python3 -m venv .venv
source .venv/bin/activate
pip install .
evalgate compare examples/baseline.jsonl examples/candidate_worse.jsonl --config examples/evalgate.toml --html report.html
```

The files in `examples/` are synthetic. The command prints a Markdown report and exits with code 1. It starts like this:

```text
## evalgate: FAIL

correct got worse by 0.0875, and this is unlikely to be noise (adjusted p = 1.58e-07, 95% interval [-0.1194, -0.05474]).
```

`report.html` holds the same report with each interval drawn against zero and the margin.

## Usage

### Input files

Each line is one scored example:

```json
{"id": "q-17", "metrics": {"correct": 1, "quality": 0.82}, "slices": {"topic": "refunds"}}
```

Both files must contain the same ids. For repeated trials, write several rows with the same id and a different `trial` value.

### Example files

| Compare | What it shows | Verdict |
|---|---|---|
| `baseline.jsonl` with `candidate_worse.jsonl` | A real drop, mostly on the `refunds` topic | FAIL |
| `baseline.jsonl` with `candidate_neutral.jsonl` | Almost no change on 400 examples | PASS |
| `small_baseline.jsonl` with `small_candidate.jsonl` | 40 examples, too few to decide | INCONCLUSIVE |
| `trials_baseline.jsonl` with `trials_candidate.jsonl` | Five trials for each of 120 examples | FAIL |

The first two verdicts use `--config examples/evalgate.toml`, and the last two use no config.

### Command options

| Option of `evalgate compare` | What it does |
|---|---|
| `--config PATH` | Read settings from a TOML or YAML file |
| `--alpha`, `--margin`, `--seed` | Override the value from the config |
| `--slice NAME` | Report a slice. Repeat it for several |
| `--gate-slices` | Require every selected slice of each gated metric to pass |
| `--markdown PATH`, `--json PATH`, `--html PATH` | Write reports |
| `--allow-inconclusive` | Exit 0 instead of 2 when the verdict is INCONCLUSIVE |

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

| Setting | Default | Meaning |
|---|---|---|
| `alpha` | 0.05 | Significance level. The intervals use 1 - alpha |
| `margin` | 0.02 | Largest regression you can accept. Each metric can set its own |
| `resamples` | 5000 | Bootstrap and permutation resamples, at least 1000 |
| `seed` | 0 | Random seed |
| `min_examples` | 20 | Fewest examples that can give a PASS |
| `slices` | none | Slice names to report |
| `gate_slices` | false | Make the slices count towards the verdict |
| `type` (per metric) | `auto` | `auto`, `binary` or `numeric` |

### Gating slices

Slices are informational by default. Use `--slice language --gate-slices`, or set `slices = ["language"]` and `gate_slices = true` at the top of the config, to require every observed language to pass.

- Choose the groups before examining results.
- All gated metrics and their gated groups share one Holm correction for failures.
- Groups below `min_examples` cannot pass, and missing labels are an input error.
- Only groups in the input are tested. A language absent from both files is invisible.

### How many examples do I need?

```bash
evalgate power --effect 0.05 --discordant 0.20
# About 658 paired examples are needed to detect a true drop of 0.05 with 80% power (alpha 0.05).
```

`--discordant` is the share of examples whose pass/fail outcome flips between versions. For numeric metrics, use `--sd` with the standard deviation of per-example differences. Add `--n 200` to get the power at a fixed size instead.

### GitHub Action

```yaml
- uses: actions/checkout@v4
- run: python run_evals.py --out candidate.jsonl   # your own eval script
- uses: datrisaladi/evalgate@main
  with:
    baseline: evals/baseline.jsonl
    candidate: candidate.jsonl
    config: evals/evalgate.toml
```

| Input | Default | Meaning |
|---|---|---|
| `baseline`, `candidate` | required | Paths to the two JSONL files |
| `config` | none | TOML or YAML config file |
| `allow-inconclusive` | `"false"` | Set to `"true"` to let INCONCLUSIVE through |
| `report-dir` | `evalgate-report` | Folder for the reports |

The report goes to the job summary, and Markdown, JSON and HTML copies go to `evalgate-report/`. The verdict is available as the `verdict` output. The action sets up Python 3.12 on the runner.

### Development

```bash
pip install -e ".[dev,experiments]"
pytest
python experiments/simulate.py   # several minutes; rewrites experiments/results/
```

## Project structure

```text
evalgate/
├── action.yml              GitHub Action wrapper
├── src/evalgate/
│   ├── cli.py              compare and power commands, exit codes
│   ├── data.py             loads and checks the JSONL files
│   ├── config.py           TOML and YAML settings
│   ├── stats.py            tests, intervals, Holm correction, power
│   ├── compare.py          turns two result sets into a verdict
│   └── report.py           Markdown and HTML reports
├── examples/               synthetic data, a sample config and generate.py
├── experiments/
│   ├── simulate.py         the simulation behind the results
│   └── results/            simulation.csv, .json and .png
└── tests/                  pytest suite
```

## Limitations

- The simulation is synthetic and covers one metric at a time. It does not test slices, repeated trials or Holm correction across several metrics.
- The percentile bootstrap can be too narrow on small or skewed samples, so treat numeric results on skewed metrics with care. If a numeric metric is identical on every example, the interval has zero width and evalgate returns PASS from `min_examples` (default 20) upwards.
- Examples are assumed independent. Near-duplicate prompts make the results look more certain than they are.
- evalgate cannot tell whether your metric or LLM judge is any good. It only measures whether the score moved.
- Re-running until you get a PASS defeats the error rates.

## Troubleshooting

| Message | Fix |
|---|---|
| `example ids do not match` | Score the same examples in both files. If the candidate crashed on some, record them as failures instead of dropping them |
| `duplicate id` | Add a different `trial` value to each row if these are repeated trials |
| `YAML config needs PyYAML` | Run `pip install ".[yaml]"` or use a TOML file |
| `metric '...' is missing` | Give every example a value for each metric, or list only the shared metrics in the config |

## Author

**Datri Saranya Saladi** ([@datrisaladi](https://github.com/datrisaladi)), [datri.dev](https://datri.dev)

## Acknowledgements

Built on [NumPy](https://numpy.org) and [SciPy](https://scipy.org). The methods come from:

- Q. McNemar (1947), "Note on the sampling error of the difference between correlated proportions or percentages", *Psychometrika*.
- S. Holm (1979), "A simple sequentially rejective multiple test procedure", *Scandinavian Journal of Statistics*.
- D. G. Bonett and R. M. Price (2012), "Adjusted Wald confidence interval for a difference of binomial proportions based on paired data", *Journal of Educational and Behavioral Statistics*.

## License

[MIT](LICENSE)
