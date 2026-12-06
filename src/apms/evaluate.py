"""End-to-end evaluation: dev seed, out-of-sample seeds, stress scenarios and an
equal-weight benchmark, with invariant replay on every account, a determinism
check across worker counts, and a JSON/Markdown/HTML report."""
from __future__ import annotations

import json
import os
import platform
import statistics as st
import sys
import time
from pathlib import Path

from .invariants import INVARIANTS
from .market import SCENARIOS
from .metrics import percentile, sign_test_p, twr_returns
from .orchestrator import RunConfig, run_digest, run_many
from .universe import INSTRUMENTS, TRADING_DAYS

DEV_SEED = 7                              # the only seed looked at while building
OOS_SEEDS = (101, 102, 103, 104, 105)     # scored once, never tuned on
STRESS_SEED = 201


def suite(quick: bool = False) -> list[tuple[str, RunConfig]]:
    n = 20 if quick else 50
    oos = OOS_SEEDS[:2] if quick else OOS_SEEDS
    stress = ("crash", "halt", "combined") if quick else SCENARIOS[1:]
    runs = [("dev", RunConfig(DEV_SEED, n_clients=n))]
    runs += [(f"oos-{s}", RunConfig(s, n_clients=n)) for s in oos]
    runs += [(f"bench-{s}", RunConfig(s, n_clients=n, strategy="naive")) for s in oos]
    runs += [(f"stress-{sc}", RunConfig(STRESS_SEED, scenario=sc, n_clients=n)) for sc in stress]
    return runs


def _summary(label: str, cfg: RunConfig, res: list[dict]) -> dict:
    inv = {k: sum(d["invariants"][k] for d in res) for k in INVARIANTS}
    perf = [d["perf"] for d in res]
    lat = [x for d in res for x in d["decision_us"]]
    days = cfg.horizon
    avg_nav = [sum(d["nav"]) / days for d in res]
    return {
        "label": label, "seed": cfg.seed, "scenario": cfg.scenario, "strategy": cfg.strategy,
        "clients": len(res), "days": days,
        "invariants": inv,
        "invariants_pass": all(v == 0 for v in inv.values()),
        "blocked_breach_days": sum(d["invariants"]["I1_blocked_breach_days"] for d in res),
        "max_nav_rel_error": max(d["invariants"]["max_nav_rel_error"] for d in res),
        "decisions": sum(d["decisions"] for d in res),
        "repairs": sum(d["repairs"] for d in res),
        "rejections": sum(d["rejections"] for d in res),
        "trades": sum(len(d["trades"]) for d in res),
        "mean_ann_return": st.mean(p["ann_return"] for p in perf),
        "mean_ann_vol": st.mean(p["ann_vol"] for p in perf),
        "median_sharpe": st.median(p["sharpe"] for p in perf),
        "worst_max_drawdown": max(p["max_drawdown"] for p in perf),
        "mean_turnover_pa": st.mean(p["turnover_pa"] for p in perf),
        "cost_bps_pa": st.mean(d["costs"] / a * TRADING_DAYS / days * 1e4 for d, a in zip(res, avg_nav)),
        "decision_us_p50": percentile(lat, 0.5), "decision_us_p99": percentile(lat, 0.99),
        "digest": run_digest(res),
    }


def _risk_bands(results: list[list[dict]]) -> list[dict]:
    from .clients import RISK_BANDS
    rows = []
    for r in sorted(RISK_BANDS):
        ds = [d for res in results for d in res if d["risk_score"] == r]
        if not ds:
            continue
        P = [d["perf"] for d in ds]
        rows.append({"risk_score": r, "accounts": len(ds), "vol_ceiling": RISK_BANDS[r][2],
                     "max_equity": RISK_BANDS[r][0],
                     "mean_ann_return": st.mean(p["ann_return"] for p in P),
                     "mean_ann_vol": st.mean(p["ann_vol"] for p in P),
                     "max_realised_vol": max(p["ann_vol"] for p in P),
                     "median_sharpe": st.median(p["sharpe"] for p in P),
                     "worst_max_drawdown": max(p["max_drawdown"] for p in P)})
    return rows


def _paired(agent: list[list[dict]], bench: list[list[dict]]) -> dict:
    diffs_sh, diffs_dd, diffs_ret = [], [], []
    for a_run, b_run in zip(agent, bench):
        for a, b in zip(a_run, b_run):
            assert a["client_id"] == b["client_id"]
            diffs_sh.append(a["perf"]["sharpe"] - b["perf"]["sharpe"])
            diffs_dd.append(a["perf"]["max_drawdown"] - b["perf"]["max_drawdown"])
            diffs_ret.append(a["perf"]["ann_return"] - b["perf"]["ann_return"])
    n = len(diffs_sh)
    wins = sum(1 for x in diffs_sh if x > 0)
    dd_wins = sum(1 for x in diffs_dd if x < 0)
    return {"pairs": n, "sharpe_wins": wins, "sharpe_win_rate": wins / n if n else 0.0,
            "sharpe_sign_test_p": sign_test_p(wins, n),
            "mean_sharpe_diff": st.mean(diffs_sh) if n else 0.0,
            "mean_return_diff": st.mean(diffs_ret) if n else 0.0,
            "drawdown_wins": dd_wins, "drawdown_sign_test_p": sign_test_p(dd_wins, n),
            "mean_drawdown_diff": st.mean(diffs_dd) if n else 0.0}


def _index(res: list[dict]) -> list[float]:
    """Mean time-weighted wealth index across accounts."""
    curves = []
    for d in res:
        lvl, c = 1.0, []
        for r in twr_returns(d["nav"], d["flows"], d["initial_value"]):
            lvl *= 1.0 + r
            c.append(lvl)
        curves.append(c)
    return [sum(c[t] for c in curves) / len(curves) for t in range(len(curves[0]))]


def evaluate(out: str = "out", workers: int | None = None, quick: bool = False) -> int:
    workers = workers or os.cpu_count() or 1
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    runs = suite(quick)
    cfgs = [c for _, c in runs]
    t0 = time.perf_counter()
    merged = run_many(cfgs, workers=workers)
    wall = time.perf_counter() - t0

    # determinism: the dev run again in ONE process, unsharded, must match byte for byte
    t1 = time.perf_counter()
    single = run_many([cfgs[0]], workers=1, shards=1)[cfgs[0]]
    single_wall = time.perf_counter() - t1
    deterministic = run_digest(single) == run_digest(merged[cfgs[0]])

    summaries = [_summary(label, cfg, merged[cfg]) for label, cfg in runs]
    oos_agent = [merged[c] for l, c in runs if l.startswith("oos-")]
    oos_bench = [merged[c] for l, c in runs if l.startswith("bench-")]
    client_days = sum(c.n_clients * c.horizon for c in cfgs)
    report = {
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "cpu_count": os.cpu_count(), "workers": workers,
                        "instruments": len(INSTRUMENTS), "quick": quick},
        "runs": summaries,
        "all_invariants_pass": all(s["invariants_pass"] for s in summaries) and deterministic,
        "deterministic_across_workers": deterministic,
        "oos_vs_benchmark": _paired(oos_agent, oos_bench),
        "oos_risk_bands": _risk_bands(oos_agent),
        "timing": {"wall_seconds": wall, "client_days": client_days,
                   "client_days_per_sec": client_days / wall,
                   "single_process_dev_seconds": single_wall,
                   "single_process_client_days_per_sec": cfgs[0].n_clients * cfgs[0].horizon / single_wall},
        "curves": {"oos-agent": _index(oos_agent[0]), "oos-bench": _index(oos_bench[0]),
                   **{l: _index(merged[c]) for l, c in runs if l.startswith("stress-")}},
    }
    (outp / "report.json").write_text(json.dumps(report, indent=1))
    _write_trades(outp / "trades_dev.csv", merged[cfgs[0]])
    from .report import render_html, render_markdown
    (outp / "report.md").write_text(render_markdown(report), encoding="utf-8")
    (outp / "report.html").write_text(render_html(report), encoding="utf-8")
    print(render_markdown(report, brief=True))
    return 0 if report["all_invariants_pass"] else 1


def _write_trades(path: Path, res: list[dict]) -> None:
    lines = ["day,client,ticker,side,qty,price,value,batch_id"]
    for d in res:
        for t, idx, qty, price, bid in d["trades"]:
            lines.append(f"{t},{d['client_id']},{INSTRUMENTS[idx].ticker},{'BUY' if qty > 0 else 'SELL'},"
                         f"{abs(qty):.6f},{price:.6f},{abs(qty * price):.2f},{bid}")
    path.write_text("\n".join(lines) + "\n")
