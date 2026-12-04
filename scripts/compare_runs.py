#!/usr/bin/env python3
"""Compare two runs of slurms/volratio_jz.slurm on their common points (e.g. mixed vs pure).

    python scripts/compare_runs.py --runs pilot pilot_pure

For every point present in both runs and every bit-width: gamma_x and its se in each run, the
difference in units of the combined se (|z| > 3 is suspicious), the convergence flags, and the
cost (records per chain, core-hours). Run scripts/aggregate_volratio.py on both runs first
(it writes the summary.csv files read here).
"""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(D, run):
    f = D / run / "summary.csv"
    if not f.exists():
        raise SystemExit(f"{f} missing: run  python scripts/aggregate_volratio.py --run {run}")
    return {(r["model"], int(r["idx"]), int(r["bits"])): r for r in csv.DictReader(open(f))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs=2, required=True, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--out-root", default=str(ROOT / "results" / "volratio" / "jz"))
    a = ap.parse_args()
    D = Path(a.out_root)
    A, B = (load(D, r) for r in a.runs)
    keys = sorted(set(A) & set(B))
    if not keys:
        raise SystemExit("no common (model, idx, bits)")
    ra, rb = a.runs
    print(f"{'model':>5} {'idx':>6} {'b':>3} | {ra + ' gamma':>14} {'se':>7} {'conv':>5} | "
          f"{rb + ' gamma':>14} {'se':>7} {'conv':>5} | {'z':>6}")
    for k in keys:
        x, y = A[k], B[k]
        ga, gb, sa, sb = (float(x["gamma"]), float(y["gamma"]), float(x["se"]), float(y["se"]))
        s = math.hypot(sa, sb)
        z = (ga - gb) / s if s > 0 else (0.0 if ga == gb else math.inf)
        print(f"{k[0]:>5} {k[1]:>6} {k[2]:>3} | {ga:>14.4f} {sa:>7.4f} {x['converged']:>5} | "
              f"{gb:>14.4f} {sb:>7.4f} {y['converged']:>5} | {z:>6.1f}")
    print("\ncost per point (records per chain, core-hours = sum over the chains):")
    print(f"{'model':>5} {'idx':>6} | {ra + ' records':>16} {'hours':>8} | {rb + ' records':>16} {'hours':>8}")
    tot = [0.0, 0.0]
    for m, i in sorted({(k[0], k[1]) for k in keys}):
        x = next(A[k] for k in keys if k[:2] == (m, i))
        y = next(B[k] for k in keys if k[:2] == (m, i))
        tot[0] += float(x["hours"])
        tot[1] += float(y["hours"])
        print(f"{m:>5} {i:>6} | {x['records']:>16} {float(x['hours']):>8.2f} | "
              f"{y['records']:>16} {float(y['hours']):>8.2f}")
    print(f"{'total':>12} | {'':>16} {tot[0]:>8.2f} | {'':>16} {tot[1]:>8.2f}")


if __name__ == "__main__":
    main()
