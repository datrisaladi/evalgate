"""Loading and validating eval result files."""

from __future__ import annotations

import json
from pathlib import Path

MAX_ABS = 1e100  # larger values overflow when differences are squared


class EvalGateError(Exception):
    """A problem with the input that the user can fix."""


def _preview(ids, limit=5):
    ids = sorted(ids)
    more = f" and {len(ids) - limit} more" if len(ids) > limit else ""
    return ", ".join(repr(i) for i in ids[:limit]) + more


def load_results(path) -> dict[str, list[dict]]:
    """Read a JSONL file into {example id: [trial records]}."""
    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8-sig").split("\n")
    except (OSError, UnicodeDecodeError) as exc:
        raise EvalGateError(f"cannot read {path}: {exc}") from exc
    out: dict[str, list[dict]] = {}
    seen = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvalGateError(f"{where}: invalid JSON ({exc.msg})") from exc
        except (ValueError, RecursionError) as exc:
            raise EvalGateError(f"{where}: JSON has an oversized number or is nested too deeply") from exc
        if not isinstance(row, dict):
            raise EvalGateError(f"{where}: expected a JSON object")
        if isinstance(row.get("id"), bool) or not isinstance(row.get("id"), (str, int)):
            raise EvalGateError(f"{where}: 'id' must be a string or an integer")
        if not isinstance(row.get("metrics"), dict) or not row["metrics"]:
            raise EvalGateError(f"{where}: 'metrics' must be a non-empty object")
        for name, value in row["metrics"].items():
            if not isinstance(value, (bool, int, float)) or not abs(value) <= MAX_ABS:
                raise EvalGateError(f"{where}: metric '{name}' must be a finite number (at most 1e100 in size) or true/false")
        if not isinstance(row.get("slices", {}), dict):
            raise EvalGateError(f"{where}: 'slices' must be an object")
        ident, trial = str(row["id"]), row.get("trial")
        key = (ident, json.dumps(trial))
        if key in seen:
            hint = (f"trial {trial!r} appears twice" if trial is not None else
                    "add a distinct 'trial' field to each row if these are repeated trials")
            raise EvalGateError(f"{where}: duplicate id {ident!r}; {hint}")
        seen.add(key)
        rows = out.setdefault(ident, [])
        if rows and rows[0].get("slices", {}) != row.get("slices", {}):
            raise EvalGateError(f"{where}: id {ident!r} has different slices across trials")
        rows.append(row)
    if not out:
        raise EvalGateError(f"{path} contains no results")
    return out


def check_paired(baseline, candidate):
    only_b, only_c = baseline.keys() - candidate.keys(), candidate.keys() - baseline.keys()
    if only_b or only_c:
        parts = []
        if only_b:
            parts.append(f"{len(only_b)} only in baseline ({_preview(only_b)})")
        if only_c:
            parts.append(f"{len(only_c)} only in candidate ({_preview(only_c)})")
        raise EvalGateError(
            "example ids do not match: " + "; ".join(parts) +
            ". Both files must score the same examples. If the candidate crashed on some, "
            "record them as failures instead of dropping them.")
    for ident, rows in baseline.items():
        if rows[0].get("slices", {}) != candidate[ident][0].get("slices", {}):
            raise EvalGateError(f"id {ident!r} has different slices in baseline and candidate")


def metric_values(results, name, label):
    """Return {id: [trial values]} and fail if any row lacks the metric."""
    missing = {i for i, rows in results.items() if any(name not in r["metrics"] for r in rows)}
    if missing:
        raise EvalGateError(f"metric '{name}' is missing in {label} for {len(missing)} example(s): "
                            f"{_preview(missing)}")
    return {i: [float(r["metrics"][name]) for r in rows] for i, rows in results.items()}
