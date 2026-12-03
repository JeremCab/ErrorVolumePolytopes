"""Analysis of the chains of scripts/investigate_mixing.py (one data point, several schemes).

    python scripts/analyse_mixing.py --dir results/volratio/investigate --tag mlp_s9764 --bits 4
"""
import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.volratio import ess, load_chains, split_rhat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/volratio/investigate")
ap.add_argument("--tag", default="mlp_s9764")
ap.add_argument("--bits", type=int, default=4)
ap.add_argument("--discard", type=float, default=0.1, help="fraction of each chain dropped")
a = ap.parse_args()
D = Path(a.dir)

chains = {}
for f in sorted(glob.glob(str(D / f"{a.tag}_*_seed*.npz"))):
    d = load_chains(f)
    k = d["names"].index(a.bits)
    r = d["correct"][0, :, k] / d["total"][0]
    st = np.load(f.replace(".npz", "_states.npy"))
    key = d["info"]["scheme"] + (" + rounding" if d["info"].get("rounding") else "")
    chains.setdefault(key, []).append(
        dict(r=r, lam=d["info"]["lam"], states=st, sec=d["seconds"][0], thin=d["info"]["thin"],
             len=d["total"][0]))

fig, axes = plt.subplots(2, len(chains), figsize=(6 * len(chains), 7), squeeze=False)
for j, (scheme, cs) in enumerate(chains.items()):
    T = min(len(c["r"]) for c in cs)
    disc = int(a.discard * T)
    R = [c["r"][disc:T] for c in cs]
    ess_c = [ess(x) for x in R]
    allr = np.concatenate(R)
    se = np.sqrt(np.var(allr, ddof=1) / sum(ess_c))
    tau = (T - disc) / np.mean(ess_c)                       # in records
    sec_rec = np.mean([c["sec"] / len(c["r"]) for c in cs])
    print(f"\n=== {scheme}: {len(cs)} chains x {T} records (first {disc} dropped), thin {cs[0]['thin']}")
    for c, x in zip(cs, R):
        print(f"   start lam={c['lam']:<4g} mean {x.mean():.4f}  ESS {ess(x):6.1f}  "
              f"fraction of chords with r<1: {(x < 1).mean():.3f}")
    print(f"   pooled {allr.mean():.4f} ± {se:.4f}   split R-hat {split_rhat(R):.3f}")
    print(f"   tau = {tau:.1f} records = {tau * cs[0]['thin']:.0f} moves;  {sec_rec:.3f} s per record"
          f" -> {tau * sec_rec:.1f} s per independent sample")
    t = np.arange(T)
    for c in cs:
        axes[0, j].plot(t, np.cumsum(c["r"][:T]) / (t + 1), lw=1, label=f"start λ={c['lam']:g}")
        axes[1, j].plot(t, c["r"][:T], lw=0.4)
    axes[0, j].set_title(f"{scheme}: running mean of r_t"); axes[0, j].legend(fontsize=8)
    axes[0, j].set_ylim(0, 1); axes[1, j].set_title(f"{scheme}: r_t"); axes[1, j].set_xlabel("record")
plt.tight_layout()
out = D / f"{a.tag}_traces.png"
plt.savefig(out, dpi=80)
print(f"\nfigure: {out}")

# Is there a slow direction? Regress r on the anchors (pooled over all chains), then look at
# the projection of each chain on that direction over time.
S = np.concatenate([c["states"][: len(c["r"])] for cs in chains.values() for c in cs]).astype(np.float64)
r = np.concatenate([c["r"] for cs in chains.values() for c in cs])
mu = S.mean(0)
U, s, Vt = np.linalg.svd(S - mu, full_matrices=False)
k = 50
Z = U[:, :k] * s[:k]
coef, *_ = np.linalg.lstsq(np.c_[Z, np.ones(len(r))], r, rcond=None)
pred = np.c_[Z, np.ones(len(r))] @ coef
print(f"\nanchor PCA: top 5 singular values {np.round(s[:5], 2).tolist()} ... s_50 = {s[49]:.2f}")
print(f"r explained by a linear function of the top {k} PCs of the anchors: R^2 = "
      f"{1 - np.var(r - pred) / np.var(r):.3f}")
for i in range(3):
    print(f"   corr(r, PC{i + 1}) = {np.corrcoef(r, Z[:, i])[0, 1]:+.3f}")
