"""Tests of src/volratio (exact line restriction, Hit-and-Run volume ratio) and of the
max-pool linearisation in ReLUNet.from_torch.

Run:  python -m pytest tests/test_volratio.py -q
"""
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.partition import ReLUNet  # noqa: E402
from src.volratio import (LineRestrictor, Polytope, ess, run_chain, split_rhat,  # noqa: E402
                          summarize)


def random_mlp(rng, n, sizes, m, scale=1.0):
    layers, d = [], n
    for s in list(sizes) + [m]:
        layers.append((rng.normal(size=(s, d)) * scale, rng.normal(size=s) * 0.5))
        d = s
    return ReLUNet.from_affine_layers(layers)


def torch_cnn(seed, k=2, s=2, size=8):
    torch.manual_seed(seed)
    ho = (size - k) // s + 1
    return nn.Sequential(nn.Conv2d(1, 3, 3, padding=1), nn.ReLU(), nn.MaxPool2d(k, s),
                         nn.Conv2d(3, 2, 3, padding=1), nn.ReLU(), nn.Flatten(),
                         nn.Linear(2 * ho * ho, 5), nn.ReLU(), nn.Linear(5, 4)).double().eval()


# ------------------------------------------------------- max-pool linearisation
@pytest.mark.parametrize("k,s", [(2, 2), (3, 2), (2, 1), (3, 3)])
def test_maxpool_linearisation_matches_torch(k, s):
    seq = torch_cnn(k * 10 + s, k, s)
    net = ReLUNet.from_torch(seq, (1, 8, 8))
    X = torch.randn(200, 1, 8, 8, dtype=torch.float64)
    with torch.no_grad():
        ref = seq(X).numpy()
    out, _ = net.forward(X.reshape(200, -1).numpy())
    assert np.abs(out - ref).max() < 1e-10


def test_maxpool_with_ties():
    # constant input regions make exact ties in the pool; the value must still match
    seq = torch_cnn(1)
    net = ReLUNet.from_torch(seq, (1, 8, 8))
    X = torch.zeros(5, 1, 8, 8, dtype=torch.float64)
    X[:, :, :4] = 0.7
    with torch.no_grad():
        ref = seq(X).numpy()
    assert np.abs(net.forward(X.reshape(5, -1).numpy())[0] - ref).max() < 1e-10


# ------------------------------------------------------------ line restriction
def _nets(rng):
    yield random_mlp(rng, 6, [8, 7, 5], 4)
    yield ReLUNet.from_torch(torch_cnn(int(rng.integers(1000))), (1, 8, 8))


@pytest.mark.parametrize("seed", range(4))
def test_restriction_is_exact(seed):
    rng = np.random.default_rng(seed)
    for net in _nets(rng):
        R = LineRestrictor(net)
        for _ in range(5):
            p = rng.normal(size=net.n) * 2
            q = rng.normal(size=net.n) * 2
            res = R.restrict(p, q)
            assert res.s[0] == 0.0 and res.s[-1] == 1.0 and np.all(np.diff(res.s) > 0)
            # (a) the piecewise-linear interpolation reproduces the network everywhere
            S = rng.uniform(0, 1, 500)
            ref = net.forward(p[None] + S[:, None] * (q - p)[None])[0]
            assert np.abs(res.logits_at(S) - ref).max() < 1e-9
            # (b) the activation pattern is constant inside each piece
            for i in range(res.n_pieces):
                a, b = res.s[i], res.s[i + 1]
                pts = a + (b - a) * np.array([0.1, 0.5, 0.9])
                pat = net.pattern(p[None] + pts[:, None] * (q - p)[None])
                assert (pat == pat[0]).all()
            # (c) class fractions agree with a fine grid
            fr = res.class_fractions()
            assert abs(fr.sum() - 1) < 1e-12
            G = np.linspace(0, 1, 40001)
            cls = np.argmax(net.forward(p[None] + G[:, None] * (q - p)[None])[0], 1)
            dense = np.bincount(cls, minlength=net.m) / len(G)
            assert np.abs(fr - dense).max() < 5e-4 * (res.n_pieces + 1)


def test_class_fractions_known():
    # out = (y1, 0.5): class 0 iff y1 > 0.5; one hidden layer to exercise the walk
    W1, b1 = np.array([[1.0, 0.0], [-1.0, 0.0]]), np.zeros(2)
    W2, b2 = np.array([[1.0, -1.0], [0.0, 0.0]]), np.array([0.0, 0.5])
    net = ReLUNet.from_affine_layers([(W1, b1), (W2, b2)])
    res = LineRestrictor(net).restrict(np.array([-1.0, 0.3]), np.array([3.0, 0.3]))
    fr = res.class_fractions()
    assert abs(fr[0] - 2.5 / 4) < 1e-12 and abs(fr[1] - 1.5 / 4) < 1e-12
    assert res.n_pieces == 2                      # one kink, at y1 = 0
    assert res.length == pytest.approx(4.0)


# ------------------------------------------------------------------- polytope
def test_chord_endpoints_on_boundary():
    rng = np.random.default_rng(0)
    n = 5
    A = rng.normal(size=(12, n))
    b = -np.abs(rng.normal(size=12)) - 0.2           # 0 is strictly inside
    P = Polytope(A, b, -1, 1)
    y = np.zeros(n)
    for _ in range(50):
        u = rng.normal(size=n)
        u /= np.linalg.norm(u)
        lo, hi = P.chord(y, u, P.slack(y), A @ u)
        assert lo < 0 < hi
        for t in (lo, hi):
            z = y + t * u
            assert P.margin(z) > -1e-12 and P.margin(z) < 1e-12   # on the boundary
        assert P.margin(y + 0.5 * (lo + hi) * u) > 0


def test_start_outside_is_rejected():
    P = Polytope(np.array([[1.0, 0.0]]), np.array([0.0]), -1, 1)     # y1 <= 0
    net = random_mlp(np.random.default_rng(0), 2, [3], 2)
    with pytest.raises(ValueError):
        run_chain(P, {"n": net}, 0, np.array([0.0, 0.0]), 10)          # on a face


# ------------------------------------------------------------- the estimator
def _toy(seed=0):
    """3-D polytope and a random 3-class network; the exact ratio by i.i.d. sampling."""
    rng = np.random.default_rng(seed)
    n = 3
    A = rng.normal(size=(6, n))
    b = -np.abs(rng.normal(size=6)) * 0.8 - 0.3
    P = Polytope(A, b, -1, 1)
    Y = rng.uniform(-1, 1, size=(1_500_000, n))
    Y = Y[np.all(Y @ A.T + b <= 0, axis=1)]
    for _ in range(100):          # a network whose majority class is not everywhere
        net = random_mlp(rng, n, [10, 8], 3, scale=1.5)
        cls = np.argmax(net.forward(Y)[0], 1)
        c = int(np.bincount(cls, minlength=3).argmax())
        p = float((cls == c).mean())
        if 0.3 < p < 0.85:
            break
    return P, net, c, p, np.sqrt(p * (1 - p) / len(Y))


def test_hit_and_run_estimates_the_volume_ratio():
    P, net, c, truth, se_truth = _toy()
    assert 0.2 < truth < 0.95                     # a non-trivial ratio
    res = [run_chain(P, {"N": net}, c, np.zeros(3), 20000, burn_in=200, rng=s, directions="sphere")
           for s in range(4)]
    for r in res:
        assert r.min_margin > -1e-9               # the chain never left the polytope
    sm = summarize(res, "N")
    for key in ("rb", "count"):
        est, se = sm[key]["estimate"], sm[key]["se"]
        assert abs(est - truth) < 4 * np.hypot(se, se_truth), (key, est, truth, se)
        assert sm[key]["rhat"] < 1.05
    # Rao-Blackwellisation: the chord fractions are less noisy than the counts
    assert sm["rb"]["se"] < sm["count"]["se"]


def test_coordinate_directions_also_converge():
    P, net, c, truth, se_truth = _toy(1)
    res = [run_chain(P, {"N": net}, c, np.zeros(3), 6000, burn_in=200, rng=s,
                     directions="coord") for s in range(4)]
    sm = summarize(res, "N")
    assert abs(sm["rb"]["estimate"] - truth) < 4 * np.hypot(sm["rb"]["se"], se_truth)


def test_mixed_thinned_chain_converges():
    # cheap coordinate moves between recorded chords (the setting used on real nets)
    P, net, c, truth, se_truth = _toy(2)
    res = [run_chain(P, {"N": net}, c, np.zeros(3), 3000, burn_in=50, thin=4, rng=s,
                     directions="mixed") for s in range(4)]
    assert all(r.meta["moves"] == 50 + 3000 * 4 for r in res)
    sm = summarize(res, "N")
    assert abs(sm["rb"]["estimate"] - truth) < 4 * np.hypot(sm["rb"]["se"], se_truth)
    assert sm["rb"]["rhat"] < 1.05


def test_several_networks_share_the_chain():
    P, net, c, _, _ = _toy()
    net2 = random_mlp(np.random.default_rng(5), 3, [6], 3)
    r = run_chain(P, {"a": net, "b": net2}, c, np.zeros(3), 50, rng=0)
    assert r.frac.shape == (50, 2, 3) and r.names == ["a", "b"]
    r1 = run_chain(P, {"a": net}, c, np.zeros(3), 50, rng=0)
    assert np.allclose(r.ratios("a"), r1.ratios("a"))     # same chain, same chords


def test_chord_lengths_are_recorded(tmp_path):
    from src.volratio import estimates, load_chains, save_chains, summarize
    P, net, c, _, _ = _toy()
    net2 = random_mlp(np.random.default_rng(5), 3, [6], 3)
    res = [run_chain(P, {"a": net, "b": net2}, c, np.zeros(3), 300, burn_in=20, thin=2, rng=s)
           for s in range(3)]
    for r in res:
        tot, cor = r.lengths("a")
        assert np.all(tot > 0) and np.all(cor >= 0) and np.all(cor <= tot * (1 + 1e-12))
        assert np.allclose(cor / tot, r.ratios("a"))
        assert np.allclose(r.correct_len[:, 1] / tot, r.ratios("b"))
    f = save_chains(tmp_path / "pt.npz", res, model="toy", idx=7)
    d = load_chains(f)
    assert d["total"].shape == (3, 300) and d["correct"].shape == (3, 300, 2)
    assert d["names"] == ["a", "b"] and d["c"] == c and d["info"] == {"model": "toy", "idx": 7}
    assert np.array_equal(d["total"][1], res[1].chord_len)
    assert np.array_equal(d["count"][2], res[2].count)
    for name in ("a", "b"):
        e, sm = estimates(d, name), summarize(res, name)["rb"]
        assert np.isclose(e["gamma"], sm["estimate"]) and np.isclose(e["se"], sm["se"])
        assert np.isclose(e["rhat"], sm["rhat"]) and e["n"] == 900
    with pytest.raises(ValueError):
        save_chains(tmp_path / "bad.npz", [res[0], run_chain(P, {"a": net}, c, np.zeros(3), 10, rng=0)])


# ----------------------------------------------------------------- rounding
def test_rounded_polytope_is_the_same_set():
    from src.volratio import Rounding
    P, *_ = _toy()
    rng = np.random.default_rng(1)
    L = np.tril(rng.normal(size=(3, 3))) + 3 * np.eye(3)
    R = Rounding(rng.normal(size=3) * 0.1, L)
    Pr = P.rounded(R.mu, R.L)
    W = rng.normal(size=(20000, 3)) * 0.5
    Y = W @ L.T + R.mu
    inside_y = np.all(Y @ P.A.T + P.b <= 0, axis=1) & np.all((Y >= -1) & (Y <= 1), axis=1)
    inside_w = np.all(W @ Pr.A.T + Pr.b <= 0, axis=1)
    assert inside_y.any() and (~inside_y).any() and np.array_equal(inside_y, inside_w)
    assert np.allclose(R.to_y(R.to_w(Y[0])), Y[0]) and np.allclose(L @ R.to_w_dir(Y[1]), Y[1])


def test_fit_rounding_recovers_a_covariance():
    from src.volratio import fit_rounding
    rng = np.random.default_rng(0)
    M = np.array([[2.0, 0.0, 0.0], [0.5, 0.8, 0.0], [0.0, 0.05, 0.08]])
    C = M @ M.T                                   # a valid, anisotropic covariance
    S = rng.multivariate_normal([1.0, 2.0, 3.0], C, size=200000)
    R = fit_rounding(S, reg=0.0)
    assert np.allclose(R.L @ R.L.T, C, atol=0.03) and np.allclose(R.mu, [1, 2, 3], atol=0.02)


@pytest.mark.parametrize("directions", ["mixed", "sphere"])
def test_rounded_chain_estimates_the_volume_ratio(directions):
    # a deliberately poor (anisotropic) rounding must still give the right answer:
    # rounding changes the moves, not the target
    from src.volratio import Rounding
    P, net, c, truth, se_truth = _toy(3)
    rng = np.random.default_rng(2)
    R = Rounding(np.zeros(3), np.diag([2.0, 0.2, 1.0]) + np.tril(rng.normal(size=(3, 3)), -1) * 0.3)
    res = [run_chain(P, {"N": net}, c, np.zeros(3), 3000, burn_in=50, thin=4, rng=s,
                     directions=directions, rounding=R) for s in range(4)]
    assert all(r.meta["rounded"] and r.min_margin > -1e-9 for r in res)
    sm = summarize(res, "N")
    assert abs(sm["rb"]["estimate"] - truth) < 4 * np.hypot(sm["rb"]["se"], se_truth)
    assert sm["rb"]["rhat"] < 1.05


def test_rounded_chain_with_an_active_box():
    # one half-space cutting the box: the box faces bound most chords, in rounded coordinates
    # they are general rows (tests their bookkeeping)
    from src.volratio import Rounding
    rng = np.random.default_rng(4)
    n = 3
    A, b = np.array([[1.0, 1.0, 0.5]]), np.array([-0.4])
    P = Polytope(A, b, -1, 1)
    Y = rng.uniform(-1, 1, size=(1_500_000, n))
    Y = Y[np.all(Y @ A.T + b <= 0, axis=1)]
    for _ in range(100):
        net = random_mlp(rng, n, [10, 8], 3, scale=1.5)
        cls = np.argmax(net.forward(Y)[0], 1)
        c = int(np.bincount(cls, minlength=3).argmax())
        truth = float((cls == c).mean())
        if 0.3 < truth < 0.85:
            break
    R = Rounding(np.array([-0.2, -0.2, 0.0]), np.diag([0.5, 0.8, 0.6]) + np.tril(rng.normal(size=(3, 3)), -1) * 0.2)
    res = [run_chain(P, {"N": net}, c, np.full(3, -0.5), 3000, burn_in=50, thin=4, rng=s,
                     directions=d, rounding=R) for s, d in enumerate(["mixed", "sphere"] * 2)]
    assert min(r.min_margin for r in res) > -1e-9          # never left the box
    sm = summarize(res, "N")
    assert abs(sm["rb"]["estimate"] - truth) < 4 * np.hypot(sm["rb"]["se"], np.sqrt(truth / len(Y)))


@pytest.mark.parametrize("directions", ["mixed", "sphere"])
def test_rounded_chain_is_uniform(directions):
    # uniformity of the visited points themselves: mean and mean squared norm of the anchors
    # against i.i.d. uniform samples (more sensitive than the class ratio)
    from src.volratio import Rounding
    P, *_ = _toy(3)
    rng = np.random.default_rng(0)
    Y = rng.uniform(-1, 1, size=(2_000_000, 3))
    Y = Y[np.all(Y @ P.A.T + P.b <= 0, axis=1)]
    g = lambda S: np.c_[S, (S ** 2).sum(1)]           # noqa: E731
    R = Rounding(np.zeros(3), np.diag([2.0, 0.2, 1.0]) + np.tril(np.random.default_rng(2).normal(size=(3, 3)), -1) * 0.3)
    G = [g(run_chain(P, {}, 0, np.zeros(3), 3000, burn_in=50, thin=4, rng=s, directions=directions,
                     rounding=R, keep_states=True).states) for s in range(4)]
    allg = np.concatenate(G)
    se = np.sqrt(allg.var(0) / np.sum([[ess(x[:, j]) for j in range(4)] for x in G], 0))
    assert np.all(np.abs(allg.mean(0) - g(Y).mean(0)) < 4 * se), (allg.mean(0) - g(Y).mean(0)) / se


def test_rounding_keeps_the_recorded_chords():
    # with every move recorded, the rounded chain makes the same moves as the standard one
    from src.volratio import Rounding
    P, net, c, _, _ = _toy()
    rng = np.random.default_rng(3)
    R = Rounding(rng.normal(size=3) * 0.1, np.tril(rng.normal(size=(3, 3))) + 2 * np.eye(3))
    r0 = run_chain(P, {"N": net}, c, np.zeros(3), 30, rng=5, directions="sphere")
    r1 = run_chain(P, {"N": net}, c, np.zeros(3), 30, rng=5, directions="sphere", rounding=R)
    assert np.allclose(r0.chord_len, r1.chord_len, rtol=1e-8)
    assert np.allclose(r0.frac, r1.frac, atol=1e-8)


def test_fit_rounding_iteratively_runs():
    from src.volratio import fit_rounding_iteratively
    P, *_ = _toy()
    R, hist = fit_rounding_iteratively(P, [np.zeros(3)] * 2, rounds=2, records=300, thin=3,
                                       verbose=False)
    assert len(hist) == 2 and R.L.shape == (3, 3) and np.all(np.diag(R.L) > 0)


# ----------------------------------------------------------------- diagnostics
def test_ess_of_ar1():
    rng = np.random.default_rng(0)
    rho, n = 0.8, 40000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + rng.normal()
    expected = n * (1 - rho) / (1 + rho)
    assert abs(ess(x) / expected - 1) < 0.2
    assert abs(ess(rng.normal(size=n)) / n - 1) < 0.1
    assert ess(np.ones(100)) == 100


def test_split_rhat():
    rng = np.random.default_rng(0)
    assert split_rhat([rng.normal(size=2000) for _ in range(4)]) < 1.01
    assert split_rhat([rng.normal(size=2000) + i for i in range(4)]) > 1.5


# ----------------------------------------------------------------- pipeline (Jean Zay runner)
def _pipe_cfg(**kw):
    from src.volratio.pipeline import Config
    base = dict(chains=3, block=50, min_records=100, max_records=400, thin=2, burn_moves=20,
                rhat=1.05, min_ess=150, workers=0, seed=1)
    base.update(kw)
    return Config(**base)


def test_pipeline_converges_to_the_truth(tmp_path):
    from src.volratio.pipeline import run_point, toy_problem
    pb = toy_problem(0, 3)
    rng = np.random.default_rng(0)
    Y = rng.uniform(-1, 1, size=(1_500_000, 3))
    Y = Y[np.all(Y @ pb.poly.A.T + pb.poly.b <= 0, axis=1)]
    st = run_point(toy_problem, (0, 3), _pipe_cfg(max_records=4000), tmp_path / "p", log=lambda *a: None)
    assert st["done"] and st["reason"] == "converged"
    for name, net in pb.nets.items():
        truth = float((np.argmax(net.net.forward(Y)[0], 1) == pb.c).mean())
        d = st["diagnostics"][str(name)]
        assert d["converged"] and abs(d["gamma"] - truth) < 4 * d["se"] + 3 * np.sqrt(truth / len(Y))
    from src.volratio import load_chains
    ch = load_chains(tmp_path / "p" / "chains.npz")
    assert ch["total"].shape == (3, st["records"]) and ch["correct"].shape[2] == 2
    # a finished point is not run again
    st2 = run_point(toy_problem, (0, 3), _pipe_cfg(max_records=4000), tmp_path / "p", log=lambda *a: None)
    assert st2["records"] == st["records"]


def test_pipeline_resume_is_exact(tmp_path):
    import shutil
    from src.volratio import load_chains
    from src.volratio.pipeline import run_point, toy_problem
    cfg = _pipe_cfg(rhat=0.0)                         # never converges: runs to max_records
    q = lambda *a: None                               # noqa: E731
    run_point(toy_problem, (1, 3), cfg, tmp_path / "a", log=q)
    st = run_point(toy_problem, (1, 3), cfg, tmp_path / "b", log=q, max_blocks=2)
    assert not st["done"] and st["reason"] == "paused" and st["records"] == 100
    # simulate a crash after the data of block 3 were written but before its state was
    shutil.copy(tmp_path / "b" / "state.npz", tmp_path / "state_after_2.npz")
    run_point(toy_problem, (1, 3), cfg, tmp_path / "b", log=q, max_blocks=1)
    shutil.copy(tmp_path / "state_after_2.npz", tmp_path / "b" / "state.npz")
    st = run_point(toy_problem, (1, 3), cfg, tmp_path / "b", log=q)
    assert st["done"] and st["reason"] == "max_records" and st["records"] == 400
    a, b = load_chains(tmp_path / "a" / "chains.npz"), load_chains(tmp_path / "b" / "chains.npz")
    for k in ("total", "correct", "count", "pieces"):
        assert np.array_equal(a[k], b[k]), k


def test_pipeline_parallel_equals_serial(tmp_path):
    from src.volratio import load_chains
    from src.volratio.pipeline import run_point, toy_problem
    q = lambda *a: None                               # noqa: E731
    run_point(toy_problem, (2, 3), _pipe_cfg(rhat=0.0, max_records=100), tmp_path / "s", log=q)
    run_point(toy_problem, (2, 3), _pipe_cfg(rhat=0.0, max_records=100, workers=3), tmp_path / "p", log=q)
    a, b = load_chains(tmp_path / "s" / "chains.npz"), load_chains(tmp_path / "p" / "chains.npz")
    assert np.array_equal(a["total"], b["total"]) and np.array_equal(a["correct"], b["correct"])


def test_constant_network_needs_more_records():
    from src.volratio.pipeline import diagnostics
    cfg = _pipe_cfg(min_records=100, min_records_constant=400)
    rng = np.random.default_rng(0)
    for T, conv in ((200, False), (400, True)):
        total = rng.uniform(0.5, 1.0, size=(3, T))
        correct = np.stack([total, total * rng.uniform(size=(3, T))], axis=2)   # all 1 / varying
        d = diagnostics(total, correct, ["const", "var"], cfg)
        assert d["const"]["constant"] and d["const"]["rhat"] == 1.0
        assert d["const"]["converged"] is conv
        assert not d["var"]["constant"]
    zero = diagnostics(total, np.zeros((3, 400, 1)), ["z"], _pipe_cfg(min_records_constant=800))
    assert zero["z"]["constant"] and zero["z"]["gamma"] == 0 and not zero["z"]["converged"]


def test_point_estimate():
    from src.volratio.pipeline import diagnostics, point_estimate
    rng = np.random.default_rng(1)
    count = rng.integers(0, 3, size=(4, 1000))
    p = point_estimate(count, 2, 0.2)
    assert p["gamma_pt"] == float((count[:, 200:] == 2).mean())
    assert 0 < p["se_pt"] < 0.05 and p["ess_pt"] > 1000 and p["rhat_pt"] < 1.05
    total = np.ones((4, 1000))
    d = diagnostics(total, total[:, :, None] * 0.5, ["n"], _pipe_cfg(), count[:, :, None], 2)
    assert d["n"]["gamma_pt"] == p["gamma_pt"] and d["n"]["gamma"] == 0.5


def test_finished_point_is_reopened_only_when_needed(tmp_path):
    from src.volratio.pipeline import run_point, toy_problem
    q = lambda *a: None                               # noqa: E731
    out = tmp_path / "p"
    st = run_point(toy_problem, (0, 3), _pipe_cfg(min_ess=50, max_records=2000), out, log=q)
    assert st["done"] and st["reason"] == "converged"
    T0 = st["records"]
    logs = []
    st = run_point(toy_problem, (0, 3), _pipe_cfg(min_ess=50, max_records=2000), out, log=logs.append)
    assert st["records"] == T0 and logs[-1].startswith("[done]")      # same settings: skipped
    st = run_point(toy_problem, (0, 3), _pipe_cfg(min_ess=50, max_records=T0), out, log=logs.append)
    assert st["records"] == T0 and logs[-1].startswith("[done]")      # cap reached: skipped
    st = run_point(toy_problem, (0, 3), _pipe_cfg(min_ess=50, min_records=T0 + 100,
                                                   max_records=2000), out, log=q)
    assert st["done"] and st["records"] >= T0 + 100   # stricter settings: continued
    from src.volratio import load_chains
    ch = load_chains(out / "chains.npz")
    assert ch["total"].shape[1] == st["records"]
    assert "gamma_pt" in st["diagnostics"]["4"]


def test_aggregate_script_reports_points_and_chords(tmp_path):
    import subprocess
    import sys
    from src.volratio.pipeline import run_point, toy_problem
    root = Path(__file__).resolve().parents[1]
    run_point(toy_problem, (0, 3), _pipe_cfg(min_ess=50, max_records=2000), tmp_path / "r" / "toy_s0",
              log=lambda *a: None)
    res = subprocess.run([sys.executable, str(root / "scripts" / "aggregate_volratio.py"), "--run", "r",
                          "--out-root", str(tmp_path)], capture_output=True, text=True, cwd=root)
    assert res.returncode == 0, res.stderr
    import csv
    rows = list(csv.DictReader(open(tmp_path / "r" / "summary.csv")))
    assert {r["bits"] for r in rows} == {"4", "8"}
    for r in rows:
        g, gp, se, sp = (float(r[k]) for k in ("gamma", "gamma_pt", "se", "se_pt"))
        assert abs(g - gp) < 4 * (se + sp)            # same expectation
        per_chain = [float(v) for k, v in r.items() if k.startswith("gamma_c")]
        assert len(per_chain) == 3                    # toy_problem(0, 3): 3 chains
        assert abs(np.mean(per_chain) - g) < 1e-12    # the chains have the same length


def test_rounding_noise_does_not_hide_a_constant_network():
    """correct/total of a chord entirely classified c can be 1 - 2.2e-16 (seen on MLP 0)."""
    from src.volratio.diagnostics import snap_ratios
    from src.volratio.pipeline import diagnostics
    from src.volratio.store import estimates
    rng = np.random.default_rng(3)
    total = rng.uniform(0.01, 0.1, size=(4, 500))
    correct = total * (1 - 2.2e-16 * (rng.uniform(size=(4, 500)) < 0.01))
    correct = np.stack([correct, total * 1e-17 * (rng.uniform(size=(4, 500)) < 0.01),
                        total * rng.uniform(size=(4, 500))], axis=2)
    assert (correct[:, :, 0] / total < 1).any()                 # the noise is really there
    d = diagnostics(total, correct, ["one", "zero", "half"], _pipe_cfg(min_records_constant=800))
    assert d["one"]["constant"] and d["one"]["gamma"] == 1 and d["one"]["rhat"] == 1
    assert d["zero"]["constant"] and d["zero"]["gamma"] == 0
    assert not d["one"]["converged"] and not d["zero"]["converged"]
    assert not d["half"]["constant"]
    e = estimates(dict(total=total, correct=correct, names=["one", "zero", "half"]), "one")
    assert e["constant"] and e["gamma"] == 1
    r = snap_ratios([0.5, 1 - 1e-6, np.nan])                     # real fractions are kept
    assert r[0] == 0.5 and r[1] == 1 - 1e-6 and np.isnan(r[2])
