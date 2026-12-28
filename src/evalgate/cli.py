"""Command line interface.

Exit codes: 0 PASS, 1 FAIL, 2 INCONCLUSIVE, 3 bad input or usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, stats
from .compare import compare
from .config import load_config
from .data import EvalGateError, load_results
from .report import to_html, to_markdown

EXIT = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}
EXIT_ERROR = 3


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse uses 2, which here means INCONCLUSIVE
        self.print_usage(sys.stderr)
        self.exit(EXIT_ERROR, f"evalgate: error: {message}\n")


def _parser():
    p = _Parser(prog="evalgate", description="Statistical quality gate for LLM evals.",
                epilog="Exit codes: 0 PASS, 1 FAIL, 2 INCONCLUSIVE, 3 bad input.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compare", help="compare a candidate with a baseline")
    c.add_argument("baseline")
    c.add_argument("candidate")
    c.add_argument("--config", help="TOML or YAML config file")
    c.add_argument("--alpha", type=float)
    c.add_argument("--margin", type=float, help="largest acceptable regression")
    c.add_argument("--seed", type=int)
    c.add_argument("--slice", action="append", dest="slices", metavar="NAME")
    c.add_argument("--gate-slices", action="store_true", default=None,
                   help="require every selected slice of each gated metric to pass")
    c.add_argument("--markdown", metavar="PATH")
    c.add_argument("--json", metavar="PATH")
    c.add_argument("--html", metavar="PATH")
    c.add_argument("--allow-inconclusive", action="store_true",
                   help="exit 0 instead of 2 when the result is INCONCLUSIVE")

    w = sub.add_parser("power", help="plan the eval-set size")
    w.add_argument("--effect", type=float, required=True, help="true drop to detect, e.g. 0.05")
    kind = w.add_mutually_exclusive_group(required=True)
    kind.add_argument("--discordant", type=float,
                      help="binary metric: share of examples whose outcome flips")
    kind.add_argument("--sd", type=float, help="numeric metric: sd of per-example differences")
    w.add_argument("--power", type=float, default=0.8)
    w.add_argument("--alpha", type=float, default=0.05)
    w.add_argument("--n", type=int, help="report the power at this size instead")
    return p


def _write(path, text):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
    except OSError as exc:
        raise EvalGateError(f"cannot write {path}: {exc}") from exc


def _compare(args) -> int:
    cfg = load_config(args.config)
    for name in ("alpha", "margin", "seed", "slices", "gate_slices"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    result = compare(load_results(args.baseline), load_results(args.candidate), cfg)
    markdown = to_markdown(result)
    for path, render in ((args.markdown, lambda: markdown), (args.html, lambda: to_html(result)),
                         (args.json, lambda: json.dumps(result, indent=2) + "\n")):
        if path:
            _write(path, render())
    print(markdown)
    if result["verdict"] == "INCONCLUSIVE" and args.allow_inconclusive:
        return 0
    return EXIT[result["verdict"]]


def _power(args) -> int:
    if not 0 < args.alpha < 0.5 or not 0 < args.power < 1:
        raise EvalGateError("alpha must be in (0, 0.5) and power in (0, 1)")
    if not 0 < args.effect < float("inf"):
        raise EvalGateError("effect must be a positive number")
    if args.n is not None and not 1 <= args.n <= 200_000:
        raise EvalGateError("n must be between 1 and 200000")
    if args.discordant is not None:
        if not args.effect <= args.discordant <= 1:
            raise EvalGateError("need effect <= discordant <= 1: a drop of x needs at least x flips")

        def fn(n):
            return stats.mcnemar_power(n, args.effect, args.discordant, args.alpha)
    else:
        if not 0 < args.sd < float("inf"):
            raise EvalGateError("sd must be a positive number")

        def fn(n):
            return stats.numeric_power(n, args.effect, args.sd, args.alpha)
    if args.n is not None:
        print(f"With {args.n} examples, a true drop of {args.effect:g} is detected "
              f"{100 * fn(args.n):.1f}% of the time.")
        return 0
    n = stats.smallest_n(fn, args.power)
    if n is None:
        raise EvalGateError("more than 200000 examples would be needed")
    print(f"About {n} paired examples are needed to detect a true drop of {args.effect:g} "
          f"with {100 * args.power:g}% power (alpha {args.alpha:g}).")
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # metric names may not fit a legacy console encoding
        sys.stdout.reconfigure(errors="replace")
    args = _parser().parse_args(argv)
    try:
        return {"compare": _compare, "power": _power}[args.command](args)
    except EvalGateError as exc:
        print(f"evalgate: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:  # Python would exit with 1, which here means FAIL
        print(f"evalgate: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
