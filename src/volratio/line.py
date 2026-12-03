"""Exact restriction of a ReLU network to a line segment (ExactLine).

Along a segment y(s) = p + s (q - p), s in [0, 1], a ReLU network is continuous and
piecewise affine in s. Following Sotoudeh & Thakur ("Computing Linear Restrictions of
Neural Networks", NeurIPS 2019), it is represented exactly by its values at the
breakpoints s_0 = 0 < s_1 < ... < s_K = 1, between which it is affine. The breakpoints
are found layer by layer:

  * the excitations of layer l are affine on every current segment (their inputs are),
    so they are known everywhere from their values at the breakpoints;
  * a neuron whose excitation has strictly opposite signs at the two ends of a segment
    changes state inside it, at the zero of the linear interpolation: that point is
    added as a new breakpoint;
  * values of earlier layers at the new breakpoints are obtained by linear
    interpolation, which is exact because they are affine on the old segments.

Skip connections (max-pool linearisation) are therefore no problem. On each final
segment the logits are affine, so the part of the segment where class k wins is an
interval, computed in closed form. Everything is exact up to floating point; no LP,
no sampling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.partition.relu_net import ReLUNet


@dataclass
class Restriction:
    s: np.ndarray        # (K+1,) breakpoints in [0, 1], increasing, s[0] = 0, s[-1] = 1
    out: np.ndarray      # (K+1, m) logits at the breakpoints
    length: float        # Euclidean length |q - p|

    @property
    def n_pieces(self) -> int:
        return len(self.s) - 1

    def logits_at(self, s):
        """Logits at parameters s (array), by linear interpolation (exact)."""
        s = np.atleast_1d(np.asarray(s, dtype=np.float64))
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2)
        ds = self.s[i + 1] - self.s[i]
        w = np.where(ds > 0, (s - self.s[i]) / np.where(ds > 0, ds, 1.0), 0.0)
        return self.out[i] * (1 - w)[:, None] + self.out[i + 1] * w[:, None]

    def class_at(self, s):
        return np.argmax(self.logits_at(s), axis=1)

    def class_fractions(self) -> np.ndarray:
        """Fraction of the segment (by length) on which each class is the argmax, (m,).

        On a piece [s_i, s_{i+1}] the margin out_k - out_j is affine, so
        {argmax = k} is the intersection of half-lines: an interval. Ties have zero
        length unless two logits coincide on a whole piece (then both count)."""
        O0, O1 = self.out[:-1], self.out[1:]                 # (K, m)
        ds = np.diff(self.s)                                  # (K,)
        g0 = O0[:, :, None] - O0[:, None, :]                  # (K, m, m): out_k - out_j at start
        g1 = O1[:, :, None] - O1[:, None, :]
        sl = g1 - g0                                          # slope in tau in [0, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            root = -g0 / sl
        lo = np.where(sl > 0, root, 0.0)                     # tau >= root
        hi = np.where(sl < 0, root, 1.0)                     # tau <= root
        flat_bad = (sl == 0) & (g0 < 0)                      # never >= 0 on the piece
        lo = np.where(flat_bad, np.inf, lo)
        tau_lo = np.clip(lo.max(axis=2), 0.0, 1.0)           # (K, m)
        tau_hi = np.clip(hi.min(axis=2), 0.0, 1.0)
        frac = np.maximum(tau_hi - tau_lo, 0.0) * ds[:, None]
        return frac.sum(axis=0)


class LineRestrictor:
    """Caches the layer blocks of a ReLUNet and restricts it to segments."""

    def __init__(self, net: ReLUNet):
        self.net = net
        lp = net.layer_ptr
        self.layers = []
        for l in range(len(lp) - 1):
            a, b = int(lp[l]), int(lp[l + 1])
            Wh = net.Wh[a:b, :a].tocsr()        # only earlier neurons feed layer l
            self.layers.append((a, b, net.Win[a:b].tocsr(), Wh, net.bh[a:b]))
        self.Wout_in = net.Wout_in.tocsr()
        self.Wout_h = net.Wout_h.tocsr()

    def restrict(self, p, q) -> Restriction:
        net = self.net
        p = np.asarray(p, dtype=np.float64).ravel()
        q = np.asarray(q, dtype=np.float64).ravel()
        d = q - p
        s = np.array([0.0, 1.0])
        Hv = np.zeros((2, net.H))                    # post-activations at the breakpoints
        for a, b, Win, Wh, bh in self.layers:
            zp, zd = Win @ p + bh, Win @ d           # input part, affine in s
            Z = zp[None, :] + s[:, None] * zd[None, :]
            if a > 0 and Wh.nnz:
                Z += (Wh @ Hv[:, :a].T).T
            # sign changes strictly inside a segment
            Z0, Z1 = Z[:-1], Z[1:]
            cross = ((Z0 > 0) & (Z1 < 0)) | ((Z0 < 0) & (Z1 > 0))
            if cross.any():
                seg, col = np.nonzero(cross)
                z0, z1 = Z0[seg, col], Z1[seg, col]
                t = s[seg] + (s[seg + 1] - s[seg]) * (z0 / (z0 - z1))
                t = np.clip(t, s[seg], s[seg + 1])
                s_new = np.union1d(s, t)
                if len(s_new) > len(s):
                    # interpolate everything computed so far onto the new breakpoints
                    i = np.clip(np.searchsorted(s, s_new, side="right") - 1, 0, len(s) - 2)
                    w = ((s_new - s[i]) / (s[i + 1] - s[i]))[:, None]
                    Z = Z[i] * (1 - w) + Z[i + 1] * w
                    if a > 0:
                        Hn = np.zeros((len(s_new), net.H))
                        Hn[:, :a] = Hv[i, :a] * (1 - w) + Hv[i + 1, :a] * w
                        Hv = Hn
                    else:
                        Hv = np.zeros((len(s_new), net.H))
                    s = s_new
            Hv[:, a:b] = np.maximum(Z, 0.0)
        out = (self.Wout_in @ p + net.bout)[None, :] + s[:, None] * (self.Wout_in @ d)[None, :]
        if net.H:
            out += (self.Wout_h @ Hv.T).T
        return Restriction(s=s, out=out, length=float(np.linalg.norm(d)))
