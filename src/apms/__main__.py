"""Command line: `python -m apms run` (full evaluation) or `python -m apms simulate`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .market import SCENARIOS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="apms", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="full evaluation: dev, out-of-sample, benchmark, stress, report")
    r.add_argument("--out", default="out")
    r.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    r.add_argument("--quick", action="store_true", help="smaller suite for a fast smoke run")
    s = sub.add_parser("simulate", help="one simulation, JSON summary per client")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--scenario", choices=SCENARIOS, default="base")
    s.add_argument("--strategy", choices=("agent", "naive"), default="agent")
    s.add_argument("--clients", type=int, default=50)
    s.add_argument("--days", type=int, default=504)
    s.add_argument("--out", default="out/simulation.json")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .evaluate import evaluate
        return evaluate(a.out, a.workers, a.quick)
    from .orchestrator import RunConfig, _job
    cfg = RunConfig(a.seed, a.scenario, a.clients, a.days, a.strategy)
    res = _job((cfg, [f"C{k + 1:03d}" for k in range(a.clients)]))
    rows = [{"client_id": d["client_id"], "risk_score": d["risk_score"], **d["perf"],
             "decisions": d["decisions"], "trades": len(d["trades"]),
             "invariants": d["invariants"]} for d in res]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    bad = sum(v for d in res for k, v in d["invariants"].items()
              if k not in ("max_nav_rel_error", "I1_blocked_breach_days"))
    print(f"{len(rows)} accounts, {sum(r['trades'] for r in rows)} trades, invariant violations: {bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
