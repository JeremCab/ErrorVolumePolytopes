#!/usr/bin/env python3
"""Classical accuracy vs generalized accuracy per bit-width, one figure per model.

    python scripts/plot_volratio_gacc.py --run full

Reads results/volratio/jz/<run>/summary.csv (scripts/aggregate_volratio.py) and plots, per
bit-width b, over the points of the run:
  accuracy             fraction of points x where the b-bit network predicts the class c of x
  generalized (chords) plain mean of gamma_x (mean over chords of correct / total length)
  generalized (weighted) mean of gamma_x weighted by the mean chord length of x (a linear
                       size of the polytope, not its volume)
  generalized (points) plain mean of the point-based estimate (class at each chain state)
The weighted and point-based curves are drawn only if they differ from the chord curve by
more than --tol. The band is the chord curve +- 1.96 sd/sqrt(N): the uncertainty due to the
choice of the N data points (the Monte Carlo error of the chains is much smaller).
Writes results/figures/gacc_volratio_<run>_<model>.{pdf,png}.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def aggregate(rows):
    """{model: dict(bits, accuracy, chord, chord_sd, point)} from the rows of summary.csv."""
    out = {}
    for m in sorted({r["model"] for r in rows}):
        bits = sorted({int(r["bits"]) for r in rows if r["model"] == m})
        d = dict(bits=bits, accuracy=[], chord=[], chord_sd=[], weighted=[], point=[])
        for b in bits:
            R = [r for r in rows if r["model"] == m and int(r["bits"]) == b]
            g = np.array([float(r["gamma"]) for r in R])
            d["accuracy"].append(np.mean([r["pred_at_x_correct"] == "True" for r in R]))
            d["chord"].append(g.mean())
            d["chord_sd"].append(g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0.0)
            w = np.array([float(r["mean_chord_length"]) for r in R])
            d["weighted"].append(float((w * g).sum() / w.sum()))
            d["point"].append(np.mean([float(r["gamma_pt"]) for r in R]))
        out[m] = d
    return out


def plot(model, d, n_points, out_base, tol=5e-4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = np.array(d["bits"])
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(b, d["accuracy"], "o-", color="#1f4e79", label="accuracy")
    ax.plot(b, d["chord"], "s-", color="#c0504d", label="generalized accuracy (chords)")
    lo = np.array(d["chord"]) - 1.96 * np.array(d["chord_sd"])
    hi = np.array(d["chord"]) + 1.96 * np.array(d["chord_sd"])
    ax.fill_between(b, lo, np.minimum(hi, 1.0), color="#c0504d", alpha=0.15, lw=0,
                    label="95% band (sampling of the data points)")
    chord = np.array(d["chord"])
    diff = {}
    for key, style, color, label in (("weighted", "D--", "#8064a2", "generalized accuracy (weighted)"),
                                     ("point", "^--", "#4f8a3c", "generalized accuracy (points)")):
        if key in d:
            diff[key] = float(np.max(np.abs(np.array(d[key]) - chord)))
            if diff[key] > tol:
                ax.plot(b, d[key], style, color=color, label=label, ms=5)
    ax.set_xticks(b)
    ax.set_xlabel("bit-width $b$")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{model.upper()} ({n_points} points)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=200)
    plt.close(fig)
    return diff


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "volratio" / "jz"))
    ap.add_argument("--fig-dir", default=str(ROOT / "results" / "figures"))
    ap.add_argument("--tol", type=float, default=5e-4,
                    help="draw the weighted / point-based curve if it differs from the chord "
                         "one by more than this")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(Path(a.out_root) / a.run / "summary.csv")))
    Path(a.fig_dir).mkdir(parents=True, exist_ok=True)
    for m, d in aggregate(rows).items():
        n = sum(1 for r in rows if r["model"] == m) // len(d["bits"])
        base = Path(a.fig_dir) / f"gacc_volratio_{a.run}_{m}"
        diff = plot(m, d, n, base, a.tol)
        print(f"{m}: written {base}.pdf/.png  (max difference with the chord curve: "
              + ", ".join(f"{k} {v:.2e}" for k, v in diff.items()) + ")")


if __name__ == "__main__":
    main()
