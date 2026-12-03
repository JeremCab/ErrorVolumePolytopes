"""Tests of src/partition against brute force on small networks.

A partition is correct iff
  (a) the leaves cover the extended polytope (checked on many sampled points),
  (b) every leaf is full-dimensional and Ñ has the recorded activation pattern on it
      (checked at its Chebyshev centre, computed independently with linprog),
  (c) the leaf patterns are pairwise distinct (a pattern defines one convex cell),
  (d) the affine output map of every leaf equals Ñ on the leaf.
Run:  python -m pytest tests/test_partition.py -q
"""
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import linprog

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.partition import (DFSPartition, PartitionConfig, PartitionStore, PolytopeLP,  # noqa: E402
                           ReLUNet, leaf_of_points, linear_region_polytope)


# ----------------------------------------------------------------- helpers
def random_net(rng, n, sizes, m, scale=1.0):
    layers, d = [], n
    for s in list(sizes) + [m]:
        layers.append((rng.normal(size=(s, d)) * scale, rng.normal(size=s) * 0.5))
        d = s
    return ReLUNet.from_affine_layers(layers)


def perturb(net, rng, eps):
    """Ñ = N with perturbed weights (stands for a quantized network)."""
    def p(M):
        M = sp.csr_matrix(M, copy=True)
        M.data = M.data * (1 + eps * rng.normal(size=M.data.shape))
        return M
    return ReLUNet(net.n, p(net.Win), p(net.Wh), net.bh + eps * rng.normal(size=net.H),
                   p(net.Wout_in), p(net.Wout_h), net.bout, net.layer_ptr)


def chebyshev(A, b, lb, ub):
    """Centre and radius of the largest ball in {A y + b <= 0, lb <= y <= ub}."""
    n = A.shape[1]
    Ab = np.vstack([A, np.eye(n), -np.eye(n)])
    bb = np.concatenate([-b, np.full(n, ub), np.full(n, -lb)])
    nr = np.linalg.norm(Ab, axis=1)
    keep = nr > 0
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.c_[Ab[keep], nr[keep]], b_ub=bb[keep],
                  bounds=[(None, None)] * n + [(0, None)], method="highs")
    return res.x[:n], res.x[n]


def check_partition(net, store, A, b, lb, ub, rng, n_samples=4000):
    n = net.n
    # sample the extended polytope by rejection from the box
    Y = rng.uniform(lb, ub, size=(n_samples * 20, n))
    Y = Y[np.all(Y @ A.T + b <= 0, axis=1)][:n_samples]
    assert len(Y) > 50, "extended polytope too small for the test"
    owners = leaf_of_points(store, Y, tol=1e-9)
    assert all(len(o) >= 1 for o in owners), "a point of the polytope is in no leaf"
    # (b) full-dimensional leaves with the recorded pattern, (d) outputs
    pats = store.leaf_patterns()
    for i in range(store.n_leaves):
        Al, bl = store.leaf_polytope(i)
        c, r = chebyshev(np.vstack([A, Al]), np.concatenate([b, bl]), lb, ub)
        assert r > 1e-7, f"leaf {i} is not full-dimensional (radius {r})"
        out, xi = net.forward(c)
        assert np.array_equal(xi[0] > 0, pats[i]), f"leaf {i}: wrong pattern"
        Lout = store.leaves[i]["out"]
        assert np.allclose(Lout[:, 0] + Lout[:, 1:] @ c, out[0], atol=1e-8)
    # (c) distinct patterns
    assert len({p.tobytes() for p in pats}) == store.n_leaves
    # sampled patterns are all among the leaf patterns
    grid = {p.tobytes() for p in net.pattern(Y)}
    assert grid <= {p.tobytes() for p in pats}
    # each sampled point is in exactly one leaf, except on boundaries
    multi = sum(len(o) > 1 for o in owners)
    assert multi <= 0.01 * len(Y)


def run(net, A, b, lb, ub, x0, backend="highs", **cfg):
    lp = PolytopeLP(A, b, lb, ub, backend=backend)
    algo = DFSPartition(net, lp, x0=x0, config=PartitionConfig(**cfg))
    return algo.run(), algo


# ------------------------------------------------------------------- tests
def test_relunet_from_torch_matches_torch():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Flatten(), nn.Linear(16, 12), nn.ReLU(), nn.Dropout(0.3),
                        nn.Linear(12, 7), nn.ReLU(), nn.Linear(7, 3)).eval()
    cnn = nn.Sequential(nn.Conv2d(1, 3, 3, stride=2, padding=1), nn.ReLU(),
                        nn.Conv2d(3, 4, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(),
                        nn.Linear(16, 5), nn.ReLU(), nn.Linear(5, 3)).eval()
    X = torch.rand(20, 1, 4, 4) * 2 - 1
    Xc = torch.rand(20, 1, 8, 8) * 2 - 1
    for model, inp, shape in [(mlp, X, (1, 4, 4)), (cnn, Xc, (1, 8, 8))]:
        net = ReLUNet.from_torch(model, shape)
        with torch.no_grad():
            ref = model.double()(inp.double()).numpy()
        out, _ = net.forward(inp.reshape(20, -1).double().numpy())
        assert np.allclose(out, ref, atol=1e-10)


@pytest.mark.parametrize("seed", range(6))
def test_partition_of_box_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    net = random_net(rng, 2, [5, 4, 3], 3)
    A, b = np.zeros((0, 2)), np.zeros(0)                       # extended polytope = box
    store, algo = run(net, A, b, -1, 1, x0=rng.uniform(-1, 1, 2))
    assert store.complete
    check_partition(net, store, A, b, -1.0, 1.0, rng)


@pytest.mark.parametrize("seed", range(4))
def test_partition_of_extended_polytope(seed):
    """Ξ̄_x from an original net N, partitioned by a perturbed copy Ñ (3-D input)."""
    rng = np.random.default_rng(100 + seed)
    N = random_net(rng, 3, [6, 5], 3)
    Nq = perturb(N, rng, 0.3)
    x = rng.uniform(-1, 1, 3)
    c = int(np.argmax(N.forward(x)[0]))
    A, b = linear_region_polytope(N, x, c)
    store, algo = run(Nq, A, b, -1, 1, x0=x)
    assert store.complete
    check_partition(Nq, store, A, b, -1.0, 1.0, rng)


def test_skip_connections_maxpool_linearization():
    """max(a, b) = R(a - b) + b with a, b hidden ReLU neurons: a DAG with skip edges."""
    rng = np.random.default_rng(7)
    n = 2
    W1, b1 = rng.normal(size=(4, n)), rng.normal(size=4) * 0.3
    # hidden 0..3 = ReLU(W1 y + b1); hidden 4 = R(h0 - h1), hidden 5 = R(h2 - h3)
    Win = sp.csr_matrix(np.vstack([W1, np.zeros((2, n))]))
    Wh = np.zeros((6, 6))
    Wh[4, 0], Wh[4, 1], Wh[5, 2], Wh[5, 3] = 1, -1, 1, -1
    # outputs use max(h0,h1) = h4 + h1 and max(h2,h3) = h5 + h3  (skip edges)
    Wo = rng.normal(size=(2, 2))
    Wout_h = np.zeros((2, 6))
    Wout_h[:, 4] = Wout_h[:, 1] = Wo[:, 0]
    Wout_h[:, 5] = Wout_h[:, 3] = Wo[:, 1]
    net = ReLUNet(n, Win, sp.csr_matrix(Wh), np.r_[b1, 0, 0], sp.csr_matrix((2, n)),
                  sp.csr_matrix(Wout_h), np.zeros(2), np.array([0, 4, 6]))
    Y = rng.uniform(-1, 1, (50, n))
    h = np.maximum(Y @ W1.T + b1, 0)
    ref = np.c_[np.maximum(h[:, 0], h[:, 1]), np.maximum(h[:, 2], h[:, 3])] @ Wo.T
    assert np.allclose(net.forward(Y)[0], ref)
    A, b = np.zeros((0, n)), np.zeros(0)
    store, _ = run(net, A, b, -1, 1, x0=np.zeros(n))
    check_partition(net, store, A, b, -1.0, 1.0, rng)


@pytest.mark.parametrize("rule", ["balanced", "balanced_exact", "first"])
def test_branching_rules_give_same_cells(rule):
    rng = np.random.default_rng(3)
    net = random_net(rng, 2, [6, 5], 3)
    A, b = np.zeros((0, 2)), np.zeros(0)
    ref, _ = run(net, A, b, -1, 1, x0=np.zeros(2), branching="balanced")
    st, _ = run(net, A, b, -1, 1, x0=np.zeros(2), branching=rule)
    key = lambda s: {p.tobytes() for p in s.leaf_patterns()}
    assert key(st) == key(ref)


def test_scipy_backend_agrees():
    rng = np.random.default_rng(11)
    net = random_net(rng, 2, [5, 4], 3)
    A, b = np.zeros((0, 2)), np.zeros(0)
    s1, _ = run(net, A, b, -1, 1, x0=np.zeros(2), backend="highs")
    s2, _ = run(net, A, b, -1, 1, x0=np.zeros(2), backend="scipy")
    key = lambda s: {p.tobytes() for p in s.leaf_patterns()}
    assert key(s1) == key(s2)


def test_gurobi_backend_agrees():
    pytest.importorskip("gurobipy")
    rng = np.random.default_rng(12)
    net = random_net(rng, 2, [5, 4], 3)
    A, b = np.zeros((0, 2)), np.zeros(0)
    s1, _ = run(net, A, b, -1, 1, x0=np.zeros(2), backend="highs")
    s2, _ = run(net, A, b, -1, 1, x0=np.zeros(2), backend="gurobi")
    key = lambda s: {p.tobytes() for p in s.leaf_patterns()}
    assert key(s1) == key(s2)


def test_partial_run_resume_and_save_load(tmp_path):
    rng = np.random.default_rng(5)
    net = random_net(rng, 3, [6, 6, 4], 3)
    A, b = np.zeros((0, 3)), np.zeros(0)
    full, _ = run(net, A, b, -1, 1, x0=np.zeros(3))
    assert full.complete and full.n_leaves > 10
    # stop every 3 leaves, save, reload, resume, until complete
    d = str(tmp_path / "part")
    store = None
    for it in range(1000):
        lp = PolytopeLP(A, b, -1, 1)
        cfg = PartitionConfig(max_leaves=(0 if store is None else store.n_leaves) + 3,
                              checkpoint_dir=d)
        algo = DFSPartition(net, lp, x0=np.zeros(3), config=cfg, store=store)
        algo.run()
        store = PartitionStore.load(d)
        # leaves + frontier always cover the box
        if store.complete:
            break
    assert store.complete and it > 1
    key = lambda s: sorted(p.tobytes() for p in s.leaf_patterns())
    assert key(store) == key(full)
    check_partition(net, store, A, b, -1.0, 1.0, rng)
