"""One long chain on a real data point, for mixing diagnostics (one process per chain).

    python scripts/investigate_mixing.py --model mlp --idx 9764 --scheme mixed --lam 0 --seed 0 \
        --records 2000 --thin 784 --bits 4 --out results/volratio/investigate

--lam 0 starts at the Chebyshev centre z, --lam l in (0, 1) at x + l (z - x).
Saves the chain (chord lengths, anchors) with save_chains, plus the anchors in a separate .npy.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.volratio import LineRestrictor, Polytope, Rounding, run_chain, save_chains  # noqa: E402
from src.volratio.realdata import (approx_nets, extended_polytope, interior_start,  # noqa: E402
                                   load_model, load_point)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlp")
ap.add_argument("--idx", type=int, default=9764)
ap.add_argument("--scheme", default="mixed", choices=["mixed", "sphere", "coord"])
ap.add_argument("--lam", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--records", type=int, default=2000)
ap.add_argument("--thin", type=int, default=784)
ap.add_argument("--burn", type=int, default=0)
ap.add_argument("--bits", type=int, nargs="+", default=[4])
ap.add_argument("--out", default="results/volratio/investigate")
ap.add_argument("--rounding", default="", help=".npz of a Rounding (mu, L); empty = standard")
a = ap.parse_args()

model = load_model(a.model)
x, c = load_point(a.model, a.idx)
A, b = extended_polytope(model, a.model, x, c)
z, rho, _ = interior_start(A, b, a.model, a.idx)
xv = x.reshape(-1).double().numpy()
start = z if a.lam == 0 else xv + a.lam * (z - xv)
P = Polytope(A, b)
nets = {k: LineRestrictor(v) for k, v in approx_nets(model, a.bits).items()}
t0 = time.perf_counter()
r = run_chain(P, nets, c, start, a.records, burn_in=a.burn, thin=a.thin, rng=a.seed,
              directions=a.scheme, keep_states=True,
              rounding=Rounding.load(a.rounding) if a.rounding else None)
tag = f"{a.model}_s{a.idx}_{a.scheme}{'R' if a.rounding else ''}_lam{a.lam:g}_seed{a.seed}"
out = Path(a.out)
save_chains(out / f"{tag}.npz", [r], model=a.model, idx=a.idx, scheme=a.scheme, lam=a.lam,
            seed=a.seed, thin=a.thin, bits=a.bits, rounding=a.rounding)
np.save(out / f"{tag}_states.npy", r.states.astype(np.float32))
print(f"{tag}: {r.seconds:.0f}s, gamma(b={a.bits[0]}) = {r.ratios(a.bits[0]).mean():.4f}", flush=True)
