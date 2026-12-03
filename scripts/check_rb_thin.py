"""Check of the thinned formulas (all moves along uniform directions, every m-th recorded):
    sigma2_count(m) = c_0 + 2 sum_{k>=1} c_{mk},   sigma2_rb(m) = c_1 + 2 sum_{k>=1} c_{mk+1},
where c_j = <f, P^j f> is the lag-j autocovariance of f along the unthinned chain."""
import sys, time
import numpy as np
sys.path.insert(0, '.')
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from check_rb_variance import random_net, perturb, chebyshev, acov
from src.partition import linear_region_polytope
from src.volratio import Polytope, run_chain, LineRestrictor

rng = np.random.default_rng(4)
N = random_net(rng, 2, [4, 4], 3); Nq = perturb(N, rng, 0.6)
x = np.array([0.3, -0.3]); c = int(np.argmax(N.forward(x)[0]))
A, b = linear_region_polytope(N, x, c); P = Polytope(A, b); z, _ = chebyshev(A, b)
R_ = LineRestrictor(Nq)
m, L = 3, 80
t0 = time.perf_counter()
# autocovariances c_j of f along the unthinned chain (many independent long chains)
cs = []
for k in range(40):
    ch = run_chain(P, {'q': R_}, c, z, 10_000, burn_in=100, rng=70_000 + k, directions='sphere')
    cs.append(acov(ch.hits('q'), L))
cj = np.mean(cs, 0)
pred_c = cj[0] + 2 * cj[m::m].sum()
pred_r = cj[1] + 2 * cj[m + 1::m].sum()
# thinned chains
Rn, T = 800, 1000
mr, mc = [], []
for k in range(Rn):
    ch = run_chain(P, {'q': R_}, c, z, T, burn_in=100, thin=m, rng=80_000 + k, directions='sphere')
    mr.append(ch.ratios('q').mean()); mc.append(ch.hits('q').mean())
s2r, s2c = T * np.var(mr, ddof=1), T * np.var(mc, ddof=1)
rel = np.sqrt(2 / (Rn - 1))
print(f'2-D toy, sphere, thin={m}  ({time.perf_counter() - t0:.0f}s)')
print(f'sigma2_count measured {s2c:.4f} +- {s2c * rel:.4f}   predicted {pred_c:.4f}')
print(f'sigma2_rb    measured {s2r:.4f} +- {s2r * rel:.4f}   predicted {pred_r:.4f}')
