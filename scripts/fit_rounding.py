"""Fit a rounding (affine map to near-isotropic position) of Xi_bar_x for one data point.

    python scripts/fit_rounding.py --model mlp --idx 9764 --rounds 2 --records 1000 \
        [--initial-states 'results/volratio/investigate/mlp_s9764_mixed_*_states.npy']

Pilot chains (no networks) start at the Chebyshev centre z and at x + l (z - x),
l in {0.1, 0.5, 0.9}. Saves results/volratio/rounding/{model}_s{idx}.npz (mu, L).
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.volratio import Polytope, fit_rounding, fit_rounding_iteratively  # noqa: E402
from src.volratio.realdata import ROOT, extended_polytope, interior_start, load_model, load_point  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlp")
ap.add_argument("--idx", type=int, default=9764)
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--records", type=int, default=1000)
ap.add_argument("--thin", type=int, default=0, help="moves per recorded anchor (default n)")
ap.add_argument("--initial-states", default="", help="glob of .npy anchors for the first fit")
ap.add_argument("--seed", type=int, default=100)
a = ap.parse_args()

model = load_model(a.model)
x, c = load_point(a.model, a.idx)
A, b = extended_polytope(model, a.model, x, c)
z, rho, _ = interior_start(A, b, a.model, a.idx)
xv = x.reshape(-1).double().numpy()
P = Polytope(A, b)
starts = [z] + [xv + lam * (z - xv) for lam in (0.1, 0.5, 0.9)]
t0 = time.perf_counter()
R0 = None
if a.initial_states:
    S = np.concatenate([np.load(f).astype(np.float64)[200:] for f in sorted(glob.glob(a.initial_states))])
    R0 = fit_rounding(S)
    sd = R0.axis_sd()
    print(f"  initial fit on {len(S)} anchors: axis sd max {sd[0]:.3g}, median {np.median(sd):.3g}, "
          f"min {sd[-1]:.3g}", flush=True)
R, hist = fit_rounding_iteratively(P, starts, rounds=a.rounds, records=a.records, thin=a.thin,
                                   rng=a.seed, initial=R0)
out = ROOT / "results" / "volratio" / "rounding" / f"{a.model}_s{a.idx}.npz"
R.save(out)
print(f"saved {out} ({time.perf_counter() - t0:.0f}s)")
