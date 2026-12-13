#!/usr/bin/env python3
"""Aggregate an experiment of slurms/volratio_jz.slurm: per point and per dataset.

    python scripts/aggregate_volratio.py --run pilot [--only-converged]

Per point and bit-width (from status.json and chains.npz): gamma_x (mean over chords of
correct/total), its Monte Carlo se, ESS, split R-hat, converged/constant flags, and the mean
chord length. Writes results/volratio/jz/<run>/summary.csv and prints, per model and bit-width:

  plain mean     (1/N) sum_x gamma_x;  se_mc = sqrt(sum se_x^2)/N (Monte Carlo error),
                 sd/sqrt(N) (spread over the data points, if T is a sample of the data)
  weighted mean  sum_x w_x gamma_x / sum_x w_x with w_x = mean chord length of x (a linear size
                 of the polytope, not its volume); se_mc = sqrt(sum w^2 se^2) / sum w
  points         point-based estimate on the same chains: the fraction of chain states (one
                 uniform point per recorded chord) classified c, averaged over the points x
                 like the plain mean, with its se_mc. The chord-based plain mean is the
                 Rao-Blackwellised version of it (same expectation, smaller or equal variance).
  const          number of points where this bit-width is constant (all chords entirely
                 classified c, or none): R-hat and se are then trivial, see
                 docs/stopping_criteria.txt
  accuracy       classical accuracy of the b-bit network on the same points: fraction of the
                 points x where it predicts the class c of x (all points, converged or not).
                 The original network is correct on every point (the dataset holds the points it
                 classifies correctly), so its accuracy is 1.

summary.csv also holds gamma_c1, ..., gamma_cM: gamma_x estimated by each chain alone (same
burn-in); their mean is gamma (the chains have the same length).

Points that are not finished or not converged are counted and listed; by default they are
included (their current estimate), with --only-converged they are left out.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.volratio.diagnostics import snap_ratios  # noqa: E402
from src.volratio.pipeline import point_estimate  # noqa: E402
from src.volratio.store import load_chains  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "volratio" / "jz"))
    ap.add_argument("--only-converged", action="store_true")
    a = ap.parse_args()
    D = Path(a.out_root) / a.run
    rows = []
    for f in sorted(D.glob("*_s*/status.json")):
        st = json.loads(f.read_text())
        info, diag = st.get("info", {}), st.get("diagnostics", {})
        L = diag.get("_mean_chord_length", float("nan"))
        ch = load_chains(f.parent / "chains.npz") if (f.parent / "chains.npz").exists() else None
        burn_frac = st.get("config", {}).get("burn_frac", 0.2)
        for name, d in diag.items():
            if name.startswith("_"):
                continue
            if ch is not None:
                k = [str(n) for n in ch["names"]].index(name)
                pt = point_estimate(ch["count"][:, :st["records"], k], ch["c"], burn_frac)
                T = st["records"]
                d0 = int(burn_frac * T)
                r = snap_ratios(ch["correct"][:, d0:T, k] / ch["total"][:, d0:T])
                per_chain = {f"gamma_c{j + 1}": float(x.mean()) for j, x in enumerate(r)}
            else:
                pt = dict(gamma_pt=float("nan"), se_pt=float("nan"), ess_pt=float("nan"),
                          rhat_pt=float("nan"))
                per_chain = {}
            rows.append(dict(model=info.get("model"), idx=info.get("idx"), bits=int(name),
                             gamma=d["gamma"], se=d["se"], ess=d["ess"], rhat=d["rhat"],
                             gamma_pt=pt["gamma_pt"], se_pt=pt["se_pt"], ess_pt=pt["ess_pt"],
                             converged=d["converged"], constant=d["constant"],
                             done=st["done"], reason=st["reason"], records=st["records"],
                             mean_chord_length=L,
                             pred_at_x_correct=(info.get("pred_at_x", {}).get(name) == info.get("c")),
                             hours=sum(st.get("seconds", [])) / 3600, **per_chain))
    if not rows:
        raise SystemExit(f"no status.json under {D}")
    with open(D / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows written to {D / 'summary.csv'}\n")

    for model in sorted({r["model"] for r in rows}):
        print(f"=== {model}")
        print(f"{'bits':>4} {'points':>6} {'conv':>5} {'const':>5} {'accuracy':>9} {'plain mean':>11}"
              f" {'se_mc':>7} {'sd/sqrtN':>8} {'weighted':>9} {'se_mc':>7} {'points':>8} {'se_mc':>7}"
              f"   not converged (idx)")
        for b in sorted({r["bits"] for r in rows if r["model"] == model}):
            R = [r for r in rows if r["model"] == model and r["bits"] == b]
            bad = [r["idx"] for r in R if not r["converged"]]
            nconst = sum(bool(r["constant"]) for r in R)
            acc = float(np.mean([r["pred_at_x_correct"] for r in R]))
            use = [r for r in R if r["converged"]] if a.only_converged else R
            use = [r for r in use if math.isfinite(r["gamma"])]
            if not use:
                print(f"{b:>4} {len(R):>6} {len(R) - len(bad):>5} {nconst:>5} {acc:>9.4f}"
                      f"   (nothing to average)")
                continue
            g = np.array([r["gamma"] for r in use])
            se = np.array([r["se"] if math.isfinite(r["se"]) else np.nan for r in use])
            wt = np.array([r["mean_chord_length"] for r in use])
            N = len(g)
            se_mc = math.sqrt(np.nansum(se ** 2)) / N
            sd = g.std(ddof=1) / math.sqrt(N) if N > 1 else float("nan")
            gw = float((wt * g).sum() / wt.sum())
            se_w = math.sqrt(np.nansum((wt * se) ** 2)) / wt.sum()
            gp = np.array([r["gamma_pt"] for r in use])
            sp = np.array([r["se_pt"] for r in use], dtype=float)
            se_p = math.sqrt(np.nansum(np.where(np.isfinite(sp), sp, np.nan) ** 2)) / N
            print(f"{b:>4} {len(R):>6} {len(R) - len(bad):>5} {nconst:>5} {acc:>9.4f} {g.mean():>11.4f}"
                  f" {se_mc:>7.4f} {sd:>8.4f} {gw:>9.4f} {se_w:>7.4f} {np.nanmean(gp):>8.4f} {se_p:>7.4f}"
                  f"   {bad[:12]}{' ...' if len(bad) > 12 else ''}")
        print()


if __name__ == "__main__":
    main()
