"""Turns two sets of eval results into a verdict."""

from __future__ import annotations

import zlib

import numpy as np

from . import stats
from .config import Config, MetricConfig
from .data import EvalGateError, check_paired, metric_values


def _analyse(base, cand, ids, metric: MetricConfig, kind: str, cfg: Config, salt: str) -> dict:
    """Estimate, interval and raw p-value for one metric on the given ids."""
    sign = 1.0 if metric.higher_is_better else -1.0
    b = np.array([np.mean(base[i]) for i in ids])
    c = np.array([np.mean(cand[i]) for i in ids])
    d = sign * (c - b)
    repeated = any(len(base[i]) > 1 or len(cand[i]) > 1 for i in ids)
    wins, losses = int(np.sum(d > 0)), int(np.sum(d < 0))
    if kind == "binary" and not repeated:
        method = "exact McNemar, Bonett-Price interval"
        p = stats.mcnemar_exact(losses, wins)
        low, high = stats.paired_binary_ci(losses, wins, len(ids), cfg.alpha)
    else:
        method = ("cluster bootstrap over examples, sign-flip permutation" if repeated
                  else "paired bootstrap, sign-flip permutation")
        # A per-metric stream keeps results independent of metric order.
        rng = np.random.default_rng([cfg.seed, zlib.crc32(salt.encode())])
        p = stats.permutation_test(d, cfg.resamples, rng)
        low, high = stats.bootstrap_ci(d, cfg.alpha, cfg.resamples, rng)
        if kind == "binary":  # a bootstrap has zero width when no outcome moved
            low2, high2 = stats.clustered_binary_ci(d, cfg.alpha)
            low, high = min(low, low2), max(high, high2)
            method += ", widened to the Bonett-Price style interval"
    return {
        "n": len(ids), "baseline_mean": float(b.mean()), "candidate_mean": float(c.mean()),
        "improvement": float(d.mean()), "ci_low": low, "ci_high": high, "p_value": p,
        "wins": wins, "losses": losses, "ties": len(ids) - wins - losses,
        "sd_diff": float(d.std(ddof=1)) if len(ids) > 1 else 0.0, "method": method,
    }


def _reason(r: dict, cfg: Config) -> str:
    change = r["improvement"]
    moved = ("did not change" if change == 0 else
             f"got {'better' if change > 0 else 'worse'} by {abs(change):.4g}")
    span = f"[{r['ci_low']:+.4g}, {r['ci_high']:+.4g}]"
    level = f"{100 * (1 - cfg.alpha):g}%"
    if r["verdict"] == "PASS":
        return (f"{r['name']} {moved}. The {level} interval {span} rules out a regression "
                f"of {r['margin']:g} or more.")
    if r["verdict"] == "FAIL":
        return (f"{r['name']} {moved}, and this is unlikely to be noise "
                f"(adjusted p = {r['p_adjusted']:.3g}, {level} interval {span}).")
    text = f"{r['name']} {moved}, but the {level} interval {span} "
    if r["ci_low"] > -r["margin"]:
        text += f"comes from only {r['n']} examples; at least {cfg.min_examples} are required to pass."
        return text
    text += f"still allows a regression of {r['margin']:g} or more"
    text += ", and the drop is not proven either." if change < 0 else "."
    need = stats.n_to_pass(r["sd_diff"], r["margin"], cfg.alpha)
    if need and need > r["n"]:
        text += (f" If the change is truly neutral, about {need} examples would be needed "
                 "for an 80% chance to pass.")
    return text


def compare(baseline: dict, candidate: dict, cfg: Config) -> dict:
    """Compare two result sets loaded with `load_results`."""
    cfg.validate()
    check_paired(baseline, candidate)
    ids = sorted(baseline)
    metrics = cfg.metrics or [
        MetricConfig(name=n) for n in sorted({k for rows in baseline.values() for r in rows
                                              for k in r["metrics"]})]
    results, values = [], {}
    for m in metrics:
        base = metric_values(baseline, m.name, "baseline")
        cand = metric_values(candidate, m.name, "candidate")
        zero_one = all(v in (0.0, 1.0) for side in (base, cand) for vs in side.values() for v in vs)
        if m.type == "binary" and not zero_one:
            raise EvalGateError(f"metric '{m.name}' is set to binary but has values other than 0 and 1")
        kind = "binary" if m.type != "numeric" and zero_one else "numeric"
        values[m.name] = (base, cand, kind)
        r = _analyse(base, cand, ids, m, kind, cfg, m.name)
        r.update(name=m.name, type=kind, higher_is_better=m.higher_is_better, gate=m.gate,
                 margin=cfg.margin if m.margin is None else m.margin)
        results.append(r)

    # FAIL needs any one metric to regress, so gated p-values are Holm adjusted.
    # PASS needs every metric to pass, which needs no correction.
    slices = _slices(baseline, ids, metrics, values, cfg)
    checks = results + [r for r in slices if r.get("gate")]
    gated = [r for r in checks if r["gate"]]
    for r, p in zip(gated, stats.holm([r["p_value"] for r in gated])):
        r["p_adjusted"] = p
    for r in checks:
        r.setdefault("p_adjusted", r["p_value"])
        r["verdict"] = stats.decide(r["improvement"], r["ci_low"], r["p_adjusted"], r["margin"],
                                    cfg.alpha, r["n"], cfg.min_examples)
        r["reason"] = _reason(r, cfg)
        if "slice" in r:
            r["flag"] = r["verdict"]

    verdicts = {r["verdict"] for r in gated}
    verdict = next(v for v in ("FAIL", "INCONCLUSIVE", "PASS") if v in verdicts)
    return {
        "verdict": verdict,
        "reason": " ".join(r["reason"] for r in gated if r["verdict"] == verdict),
        "n_examples": len(ids),
        "settings": {"alpha": cfg.alpha, "margin": cfg.margin, "resamples": cfg.resamples,
                     "seed": cfg.seed, "min_examples": cfg.min_examples, "gate_slices": cfg.gate_slices},
        "metrics": results,
        "slices": slices,
    }


def _slices(baseline, ids, metrics, values, cfg) -> list[dict]:
    """Only explicitly enabled slices of gated metrics participate in the joint test."""
    out = []
    for key in cfg.slices:
        groups: dict[str, list[str]] = {}
        label_types = set()
        for i in ids:
            labels = baseline[i][0].get("slices", {})
            if cfg.gate_slices and (key not in labels or labels[key] is None):
                raise EvalGateError(f"missing gated slice '{key}' for id {i!r}")
            if cfg.gate_slices:
                value = labels[key]
                label_types.add(type(value))
                if (type(value) not in (str, int, bool) or len(label_types) > 1
                        or (isinstance(value, str) and not value.strip())):
                    raise EvalGateError(f"gated slice '{key}' needs consistent, nonempty string, integer or boolean labels")
            groups.setdefault(str(labels.get(key, "(none)")), []).append(i)
        if set(groups) == {"(none)"}:
            raise EvalGateError(f"slice '{key}' is not present in any example")
        for m in metrics:
            base, cand, kind = values[m.name]
            rows = []
            for value, members in sorted(groups.items()):
                r = _analyse(base, cand, members, m, kind, cfg, f"{m.name}/{key}/{value}")
                r.update(metric=m.name, slice=key, value=value)
                if cfg.gate_slices and m.gate:
                    r.update(gate=True, name=f"{m.name} [{key}={value}]",
                             margin=cfg.margin if m.margin is None else m.margin)
                rows.append(r)
            if cfg.gate_slices and m.gate:
                out.extend(rows)
                continue
            for r, p in zip(rows, stats.holm([r["p_value"] for r in rows])):
                r["p_adjusted"] = p
                r["flag"] = "regressed" if r["improvement"] < 0 and p < cfg.alpha else ""
            out += rows
    return out
