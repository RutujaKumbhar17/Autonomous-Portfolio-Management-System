"""Markdown and self-contained HTML rendering of the evaluation report."""
from __future__ import annotations

import html


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def _run_rows(report: dict) -> list[list[str]]:
    rows = []
    for s in report["runs"]:
        rows.append([s["label"], s["strategy"], str(s["clients"]),
                     "PASS" if s["invariants_pass"] else "FAIL",
                     str(sum(s["invariants"].values())), str(s["blocked_breach_days"]),
                     str(s["decisions"]), str(s["repairs"]), str(s["rejections"]),
                     _pct(s["mean_ann_return"]), _pct(s["mean_ann_vol"]),
                     f"{s['median_sharpe']:.2f}", _pct(s["worst_max_drawdown"]),
                     f"{s['mean_turnover_pa']:.2f}x", f"{s['cost_bps_pa']:.1f}",
                     f"{s['decision_us_p50']:.0f} / {s['decision_us_p99']:.0f}"])
    return rows


RUN_HEAD = ["run", "strategy", "accts", "invariants", "violations", "blocked days", "decisions",
            "repairs", "rejected", "ann. return", "ann. vol", "median Sharpe", "worst MDD",
            "turnover", "cost bps/yr", "decision µs p50/p99"]


def _md_table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _band_rows(report: dict) -> list[list[str]]:
    return [[str(b["risk_score"]), str(b["accounts"]), _pct(b["max_equity"]), _pct(b["vol_ceiling"]),
             _pct(b["mean_ann_return"]), _pct(b["mean_ann_vol"]), _pct(b["max_realised_vol"]),
             f"{b['median_sharpe']:.2f}", _pct(b["worst_max_drawdown"])]
            for b in report["oos_risk_bands"]]


BAND_HEAD = ["risk score", "accounts", "equity cap", "ex-ante vol cap", "mean return", "mean vol",
             "max realised vol", "median Sharpe", "worst MDD"]


def render_markdown(report: dict, brief: bool = False) -> str:
    c = report["oos_vs_benchmark"]
    t = report["timing"]
    lines = [
        "# APMS evaluation report", "",
        f"**All invariants: {'PASS' if report['all_invariants_pass'] else 'FAIL'}** · "
        f"deterministic across worker counts: {report['deterministic_across_workers']} · "
        f"{t['client_days']:,} client-days in {t['wall_seconds']:.1f} s "
        f"({t['client_days_per_sec']:,.0f}/s on {report['environment']['workers']} workers; "
        f"{t['single_process_client_days_per_sec']:,.0f}/s single process)", "",
        _md_table(RUN_HEAD, _run_rows(report)), "",
        f"**Out-of-sample agent vs equal-weight benchmark** ({c['pairs']} paired accounts): "
        f"higher Sharpe in {c['sharpe_wins']} ({_pct(c['sharpe_win_rate'])}, sign-test p = "
        f"{c['sharpe_sign_test_p']:.2g}); mean Sharpe difference {c['mean_sharpe_diff']:+.2f}; "
        f"mean return {c['mean_return_diff'] * 100:+.2f} pp; shallower drawdown in "
        f"{c['drawdown_wins']} (p = {c['drawdown_sign_test_p']:.2g}).", "",
    ]
    if not brief:
        lines += ["## Out-of-sample results by risk score", "", _md_table(BAND_HEAD, _band_rows(report)), "",
                  "## Environment", "", "```", *(f"{k}: {v}" for k, v in report["environment"].items()), "```", ""]
    return "\n".join(lines)


def _svg(curves: dict[str, list[float]], width: int = 760, height: int = 260) -> str:
    allv = [v for c in curves.values() for v in c]
    lo, hi = min(allv), max(allv)
    pad = (hi - lo) * 0.05 or 0.01
    lo, hi = lo - pad, hi + pad
    colors = ["#1f6feb", "#8b949e", "#d1242f", "#bf8700", "#8250df", "#1a7f37", "#cf222e", "#0969da", "#953800"]
    parts = [f'<svg viewBox="0 0 {width} {height + 20 * ((len(curves) + 2) // 3)}" role="img" '
             f'aria-label="wealth index" style="width:100%;max-width:{width}px">']
    y1 = height - (1.0 - lo) / (hi - lo) * height
    parts.append(f'<line x1="0" x2="{width}" y1="{y1:.1f}" y2="{y1:.1f}" stroke="#d0d7de" stroke-dasharray="4"/>')
    for k, (name, c) in enumerate(curves.items()):
        n = len(c)
        pts = " ".join(f"{i * width / (n - 1):.1f},{height - (v - lo) / (hi - lo) * height:.1f}"
                       for i, v in enumerate(c))
        col = colors[k % len(colors)]
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.6" points="{pts}"/>')
        lx, ly = 10 + (k % 3) * 250, height + 16 + 20 * (k // 3)
        parts.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="4" fill="{col}"/>'
                     f'<text x="{lx + 18}" y="{ly}" font-size="12">{html.escape(name)} '
                     f'({(c[-1] - 1) * 100:+.1f}%)</text>')
    parts.append("</svg>")
    return "".join(parts)


def _html_table(head: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{html.escape(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def render_html(report: dict) -> str:
    md_head = render_markdown(report, brief=True).split("\n")
    status = "PASS" if report["all_invariants_pass"] else "FAIL"
    inv_rows = []
    for s in report["runs"]:
        inv_rows.append([s["label"]] + [str(v) for v in s["invariants"].values()] + [s["digest"][:12]])
    inv_head = ["run"] + [k.split("_", 1)[0] for k in report["runs"][0]["invariants"]] + ["digest"]
    curves = report["curves"]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>APMS evaluation report</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1180px;color:#1f2328;padding:0 16px}}
table{{border-collapse:collapse;margin:8px 0 20px;font-size:12.5px}}th,td{{border:1px solid #d0d7de;padding:4px 7px;text-align:right}}
th{{background:#f6f8fa}}td:first-child,th:first-child{{text-align:left}}.ok{{color:#1a7f37}}.bad{{color:#cf222e}}
h1{{font-size:22px}}h2{{font-size:17px;margin-top:28px}}.note{{color:#57606a}}</style></head><body>
<h1>Autonomous Portfolio Management System: evaluation</h1>
<p class="{'ok' if status == 'PASS' else 'bad'}"><b>All invariants {status}</b></p>
<p>{html.escape(md_head[4])}</p>
<h2>Runs</h2>{_html_table(RUN_HEAD, _run_rows(report))}
<p>{html.escape(md_head[-2])}</p>
<h2>Invariant violations per run (independent ledger replay)</h2>
<p class="note">I1 end-of-day hard breach · I2 unsuitable buy · I3 halted trade · I4 liquidity cap · I5 NAV mismatch · I6 short/overdraft · I7 double fill · I8 off-market fill. "Blocked days" in the run table are days a halt or the liquidity cap made a limit unreachable; they are reported, not hidden.</p>
{_html_table(inv_head, inv_rows)}
<h2>Out-of-sample results by risk score</h2>{_html_table(BAND_HEAD, _band_rows(report))}
<h2>Mean time-weighted wealth index</h2>
<p class="note">First out-of-sample seed, agent vs equal-weight benchmark</p>
{_svg({k: v for k, v in curves.items() if k.startswith('oos')})}
<p class="note">Stress scenarios (seed {report['runs'][-1]['seed']})</p>
{_svg({k: v for k, v in curves.items() if k.startswith('stress')})}
<h2>Environment</h2><pre>{html.escape(chr(10).join(f'{k}: {v}' for k, v in report['environment'].items()))}</pre>
</body></html>"""
