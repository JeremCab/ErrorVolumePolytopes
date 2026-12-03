"""Numerical check of the variance identity for Hit-and-Run with exact chord fractions.

Claim (pure Hit-and-Run, every move recorded, stationary chain):
    lag-k autocovariance of r_t      = lag-(k+1) autocovariance of f(z_t)        (k >= 0)
    sigma2_count - sigma2_rb         = Var_pi(f) + Var(r_t)   ( = Var f + Cov(f(Y0), f(Y1)) )
For the "mixed" scheme there is no proof; we only measure.
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

sys.path.insert(0, '.')
from src.partition import ReLUNet, linear_region_polytope
from src.volratio import Polytope, run_chain, LineRestrictor


def box_rows(n, lo=-1., hi=1.):
    return np.vstack([np.eye(n), -np.eye(n)]), np.concatenate([-np.full(n, hi), np.full(n, lo)])


def chebyshev(A, b):
    Ab, bb = box_rows(A.shape[1]); Ab, bb = np.vstack([A, Ab]), np.concatenate([b, bb])
    nr = np.linalg.norm(Ab, axis=1); n = A.shape[1]
    r = linprog(np.r_[np.zeros(n), -1], A_ub=np.c_[Ab, nr], b_ub=-bb,
                bounds=[(None, None)] * n + [(0, None)], method='highs')
    return r.x[:n], r.x[n]


def random_net(rng, n, sizes, m):
    layers, d = [], n
    for s in list(sizes) + [m]:
        layers.append((rng.normal(size=(s, d)), rng.normal(size=s) * 0.5)); d = s
    return ReLUNet.from_affine_layers(layers)


def perturb(net, rng, eps):
    def p(M):
        M = sp.csr_matrix(M, copy=True); M.data = M.data * (1 + eps * rng.normal(size=M.data.shape)); return M
    return ReLUNet(net.n, p(net.Win), p(net.Wh), net.bh + eps * rng.normal(size=net.H),
                   p(net.Wout_in), p(net.Wout_h), net.bout, net.layer_ptr)


def acov(x, K):
    x = x - x.mean(); n = len(x)
    return np.array([np.dot(x[:n - k], x[k:]) / n for k in range(K + 1)])


def experiment(label, P, net, c, z, R, T, burn, directions, thin, seed0):
    R_ = LineRestrictor(net)
    mr, mc, ac_r, ac_f, var_r, gam = [], [], [], [], [], []
    t0 = time.perf_counter()
    for k in range(R):
        ch = run_chain(P, {'q': R_}, c, z, T, burn_in=burn, thin=thin, rng=seed0 + k,
                       directions=directions)
        r, f = ch.ratios('q'), ch.hits('q')
        mr.append(r.mean()); mc.append(f.mean())
        ac_r.append(acov(r, 6)); ac_f.append(acov(f, 7))
        var_r.append(r.var()); gam.append(f.mean())
    mr, mc = np.array(mr), np.array(mc)
    s2r, s2c = T * mr.var(ddof=1), T * mc.var(ddof=1)
    rel = np.sqrt(2 / (R - 1))                       # relative se of a variance estimate
    g = float(np.mean(gam)); vr = float(np.mean(var_r))
    ac_r, ac_f = np.mean(ac_r, 0), np.mean(ac_f, 0)
    print(f'\n=== {label}: {R} chains x {T} records, directions={directions}, thin={thin} '
          f'({time.perf_counter() - t0:.0f}s)')
    print(f'gamma ~ {g:.4f};  Var f = {g * (1 - g):.4f};  Var r = {vr:.4f}')
    print(f'sigma2_count = {s2c:.4f} (+-{s2c * rel:.4f})   sigma2_rb = {s2r:.4f} (+-{s2r * rel:.4f})   '
          f'ratio {s2c / s2r:.2f}')
    d = s2c - s2r
    print(f'difference = {d:.4f} (+-{np.hypot(s2c, s2r) * rel:.4f});  '
          f'predicted Var f + Var r = {g * (1 - g) + vr:.4f}  (pure Hit-and-Run only)')
    print('lag k          :', '  '.join(f'{k:7d}' for k in range(6)))
    print('acov r, lag k  :', '  '.join(f'{v:7.4f}' for v in ac_r[:6]))
    print('acov f, lag k+1:', '  '.join(f'{v:7.4f}' for v in ac_f[1:7]))


if __name__ == '__main__':
    R, T = int(sys.argv[1]), int(sys.argv[2])
    # 2-D toy of the notebook
    rng = np.random.default_rng(4)
    N = random_net(rng, 2, [4, 4], 3); Nq = perturb(N, rng, 0.6)
    x = np.array([0.3, -0.3]); c = int(np.argmax(N.forward(x)[0]))
    A, b = linear_region_polytope(N, x, c); P = Polytope(A, b); z, _ = chebyshev(A, b)
    experiment('2-D toy', P, Nq, c, z, R, T, 100, 'sphere', 1, 10_000)
    experiment('2-D toy', P, Nq, c, z, R, T, 100, 'coord', 1, 20_000)
    experiment('2-D toy', P, Nq, c, z, R, T, 100, 'mixed', 3, 30_000)
    # 6-D example of the notebook
    rng6 = np.random.default_rng(0); n6 = 6
    for trial in range(300):
        N6 = random_net(rng6, n6, [6, 6], 3); N6q = perturb(N6, rng6, 0.5)
        x6 = rng6.uniform(-0.5, 0.5, n6); c6 = int(np.argmax(N6.forward(x6)[0]))
        A6, b6 = linear_region_polytope(N6, x6, c6)
        Y = rng6.uniform(-1, 1, size=(1_000_000, n6)); Y = Y[np.all(Y @ A6.T + b6 <= 0, axis=1)]
        if len(Y) < 20_000:
            continue
        ref = (np.argmax(N6q.forward(Y)[0], 1) == c6).mean()
        if 0.3 < ref < 0.9:
            break
    P6 = Polytope(A6, b6); z6, _ = chebyshev(A6, b6)
    experiment('6-D', P6, N6q, c6, z6, R, T, 200, 'sphere', 1, 40_000)
    experiment('6-D', P6, N6q, c6, z6, R, T, 200, 'mixed', 6, 50_000)
