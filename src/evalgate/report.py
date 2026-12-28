"""Markdown and single-file HTML reports."""

from __future__ import annotations

from html import escape

_COLOURS = {"PASS": "#1a7f4b", "FAIL": "#b3261e", "INCONCLUSIVE": "#8a5a00"}


def _md(text) -> str:
    return escape(str(text), quote=False).replace("|", "\\|").replace("\n", " ")


def _arrow(r) -> str:
    return "" if r["higher_is_better"] else " (lower is better)"


def _cells(r):
    return (f"{r['baseline_mean']:.4g}", f"{r['candidate_mean']:.4g}", f"{r['improvement']:+.4g}",
            f"[{r['ci_low']:+.4g}, {r['ci_high']:+.4g}]", f"{r['p_adjusted']:.3g}")


def to_markdown(result: dict) -> str:
    s = result["settings"]
    lines = [f"## evalgate: {result['verdict']}", "", _md(result["reason"]), "",
             "| Metric | Baseline | Candidate | Improvement | Interval | Adjusted p | Margin | Verdict |",
             "|---|---:|---:|---:|---|---:|---:|---|"]
    for r in result["metrics"]:
        verdict = r["verdict"] if r["gate"] else f"{r['verdict']} (not gating)"
        lines.append("| " + " | ".join([_md(r["name"]) + _arrow(r), *_cells(r),
                                         f"{r['margin']:g}", verdict]) + " |")
    if result["slices"]:
        lines += ["", "### Slices" if s.get("gate_slices") else "### Slices (informational)", "",
                  "| Metric | Slice | n | Baseline | Candidate | Improvement | Interval | Adjusted p | Flag |",
                  "|---|---|---:|---:|---:|---:|---|---:|---|"]
        for r in result["slices"]:
            lines.append("| " + " | ".join([_md(r["metric"]), _md(f"{r['slice']}={r['value']}"),
                                             str(r["n"]), *_cells(r), r["flag"]]) + " |")
    lines += ["", f"{result['n_examples']} paired examples, alpha {s['alpha']:g}, "
              f"{s['resamples']} resamples, seed {s['seed']}. "
              "Improvement is oriented so that positive is better.", ""]
    return "\n".join(lines)


def _interval_svg(r) -> str:
    """One interval drawn against zero and the margin."""
    span = 1.15 * max(abs(r["ci_low"]), abs(r["ci_high"]), r["margin"], 1e-9)

    def x(v):
        return 150 + 140 * v / span

    colour = _COLOURS[r["verdict"]]
    label = escape(f"{r['name']}: improvement {r['improvement']:+.4g}, interval "
                   f"{r['ci_low']:+.4g} to {r['ci_high']:+.4g}, margin -{r['margin']:g}")
    return (f'<svg viewBox="0 0 300 34" width="300" height="34" role="img" aria-label="{label}">'
            f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="3" y2="31" stroke="#777"/>'
            f'<line x1="{x(-r["margin"]):.1f}" x2="{x(-r["margin"]):.1f}" y1="3" y2="31" '
            f'stroke="#b3261e" stroke-dasharray="3 3"/>'
            f'<line x1="{x(r["ci_low"]):.1f}" x2="{x(r["ci_high"]):.1f}" y1="17" y2="17" '
            f'stroke="{colour}" stroke-width="3"/>'
            f'<circle cx="{x(r["improvement"]):.1f}" cy="17" r="5" fill="{colour}"/></svg>')


def _table(head, rows) -> str:
    th = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def to_html(result: dict) -> str:
    s = result["settings"]
    metrics = _table(
        ["Metric", "Baseline", "Candidate", "Improvement", "Interval", "Adjusted p",
         "Interval against zero and margin", "Verdict"],
        [[escape(r["name"] + _arrow(r)), *_cells(r), _interval_svg(r),
          f'<b style="color:{_COLOURS[r["verdict"]]}">{r["verdict"]}</b>'
          + ("" if r["gate"] else " (not gating)")] for r in result["metrics"]])
    reasons = "".join(f"<li>{escape(r['reason'])} <small>({escape(r['method'])})</small></li>"
                      for r in result["metrics"])
    slices = ""
    if result["slices"]:
        note = ("Slices of gated metrics affect the verdict." if s.get("gate_slices")
                else "Informational only. They do not change the verdict.")
        slices = f"<h2>Slices</h2><p>{note}</p>" + _table(
            ["Metric", "Slice", "n", "Baseline", "Candidate", "Improvement", "Interval", "Adjusted p", "Flag"],
            [[escape(r["metric"]), escape(f"{r['slice']}={r['value']}"), str(r["n"]), *_cells(r),
              r["flag"]] for r in result["slices"]])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>evalgate: {result['verdict']}</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem;color:#1c1c1c;background:#fff}}
h1 span{{color:{_COLOURS[result['verdict']]}}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;padding:.5rem .7rem;border-bottom:1px solid #ddd;white-space:nowrap}}
small,footer{{color:#555}}
</style></head><body>
<h1>evalgate: <span>{result['verdict']}</span></h1>
<h2>Metrics</h2>{metrics}
<p><small>Solid line: no change. Dashed line: the allowed margin.</small></p>
<h2>Why</h2><ul>{reasons}</ul>
{slices}
<footer><p>{result['n_examples']} paired examples, alpha {s['alpha']:g}, {s['resamples']} resamples,
seed {s['seed']}. Improvement is oriented so that positive is better.</p></footer>
</body></html>
"""
