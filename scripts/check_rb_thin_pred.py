"""Prediction of the thinned variances with an error bar (100 chains, spread across chains)."""
import sys, numpy as np
sys.path.insert(0, '.')
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from check_rb_variance import random_net, perturb, chebyshev, acov
from src.partition import linear_region_polytope
from src.volratio import Polytope, run_chain, LineRestrictor
rng = np.random.default_rng(4)
N = random_net(rng, 2, [4, 4], 3); Nq = perturb(N, rng, 0.6)
x = np.array([0.3, -0.3]); c = int(np.argmax(N.forward(x)[0]))
A, b = linear_region_polytope(N, x, c); P = Polytope(A, b); z, _ = chebyshev(A, b)
R_ = LineRestrictor(Nq); m, L = 3, 80
pc, pr = [], []
for k in range(100):
    f = run_chain(P, {'q': R_}, c, z, 10_000, burn_in=100, rng=90_000 + k, directions='sphere').hits('q')
    cj = acov(f, L)
    pc.append(cj[0] + 2 * cj[m::m].sum()); pr.append(cj[1] + 2 * cj[m + 1::m].sum())
pc, pr = np.array(pc), np.array(pr)
print(f'predicted sigma2_count {pc.mean():.4f} +- {pc.std(ddof=1)/10:.4f}')
print(f'predicted sigma2_rb    {pr.mean():.4f} +- {pr.std(ddof=1)/10:.4f}')
