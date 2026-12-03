"""Feedforward ReLU network as a sparse DAG, in the form used by the partition algorithm.

The approximated network Ñ is stored neuron by neuron, as in the paper (Section II):

    xi_j = b_j + sum_i Win[j, i] y_i + sum_{l < j} Wh[j, l] y~_l      for hidden j,
    y~_j = max(xi_j, 0),
    out_k = bout_k + sum_i Wout_in[k, i] y_i + sum_l Wout_h[k, l] y~_l  for output k,

where y = (y_1, ..., y_n) is the network input, hidden neurons are numbered in a
topological order (so `Wh` is strictly lower triangular), and the outputs are the
excitations of the output neurons (before softmax). A layered MLP has `Win` non-zero
only on its first hidden layer and `Wh` block-subdiagonal; skip connections (e.g. the
max-pool linearization max(a, b) = R(a - b) + b) are simply extra entries of `Wh`,
`Win` or `Wout_*`.

Layers are kept only as contiguous blocks of neurons (`layer_ptr`), used to evaluate
the network quickly; the partition algorithm itself only uses the neuron-level DAG.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class ReLUNet:
    n: int                      # number of inputs
    Win: sp.csr_matrix          # (H, n)  input -> hidden
    Wh: sp.csr_matrix           # (H, H)  hidden -> hidden, strictly lower triangular
    bh: np.ndarray              # (H,)
    Wout_in: sp.csr_matrix      # (m, n)  input -> output
    Wout_h: sp.csr_matrix       # (m, H)  hidden -> output
    bout: np.ndarray            # (m,)
    layer_ptr: np.ndarray       # (L+1,) hidden layer l = neurons layer_ptr[l]:layer_ptr[l+1]

    def __post_init__(self):
        self.Win = sp.csr_matrix(self.Win, dtype=np.float64)
        self.Wh = sp.csr_matrix(self.Wh, dtype=np.float64)
        self.Wout_in = sp.csr_matrix(self.Wout_in, dtype=np.float64)
        self.Wout_h = sp.csr_matrix(self.Wout_h, dtype=np.float64)
        for M in (self.Win, self.Wh, self.Wout_in, self.Wout_h):
            M.eliminate_zeros()
            M.sort_indices()
        self.bh = np.asarray(self.bh, dtype=np.float64).ravel()
        self.bout = np.asarray(self.bout, dtype=np.float64).ravel()
        self.layer_ptr = np.asarray(self.layer_ptr, dtype=np.int64)
        H = self.H
        assert self.Win.shape == (H, self.n) and self.Wh.shape == (H, H)
        assert self.Wout_in.shape == (self.m, self.n) and self.Wout_h.shape == (self.m, H)
        assert self.layer_ptr[0] == 0 and self.layer_ptr[-1] == H
        # Wh must only point to neurons of earlier layers (needed by `forward`)
        layer_of = self.layer_of
        rows = np.repeat(np.arange(H), np.diff(self.Wh.indptr))
        if rows.size and np.any(layer_of[self.Wh.indices] >= layer_of[rows]):
            raise ValueError("Wh has an edge that does not go to a strictly later layer")
        # consumers of each hidden neuron (column structure of Wh)
        self._cons = sp.csc_matrix(self.Wh)
        self._cons.sort_indices()

    # ------------------------------------------------------------------ sizes
    @property
    def H(self) -> int:
        return self.bh.shape[0]

    @property
    def m(self) -> int:
        return self.bout.shape[0]

    @property
    def layer_of(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.layer_ptr) - 1), np.diff(self.layer_ptr))

    def preds(self, j: int):
        """Hidden predecessors of hidden neuron j and the corresponding weights."""
        a, b = self.Wh.indptr[j], self.Wh.indptr[j + 1]
        return self.Wh.indices[a:b], self.Wh.data[a:b]

    def consumers(self, j: int) -> np.ndarray:
        """Hidden neurons that take hidden neuron j as an input."""
        a, b = self._cons.indptr[j], self._cons.indptr[j + 1]
        return self._cons.indices[a:b]

    def n_hidden_preds(self) -> np.ndarray:
        return np.diff(self.Wh.indptr).astype(np.int64)

    # ------------------------------------------------------------- evaluation
    def forward(self, Y: np.ndarray):
        """Evaluate the network on the rows of Y (shape (p, n) or (n,)).

        Returns (out, xi): output excitations (p, m) and hidden excitations (p, H).
        The activation pattern is `xi > 0`.
        """
        Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
        p = Y.shape[0]
        xi = np.zeros((p, self.H))
        h = np.zeros((p, self.H))
        for l in range(len(self.layer_ptr) - 1):
            a, b = self.layer_ptr[l], self.layer_ptr[l + 1]
            z = (self.Win[a:b] @ Y.T).T + (self.Wh[a:b] @ h.T).T + self.bh[a:b]
            xi[:, a:b] = z
            h[:, a:b] = np.maximum(z, 0.0)
        out = (self.Wout_in @ Y.T).T + (self.Wout_h @ h.T).T + self.bout
        return out, xi

    def pattern(self, Y: np.ndarray) -> np.ndarray:
        return self.forward(Y)[1] > 0

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_affine_layers(cls, layers):
        """Layered network from a list [(W_1, b_1), ..., (W_L, b_L)] of affine maps.

        A ReLU follows every layer except the last one, which gives the outputs.
        W_l has shape (n_l, n_{l-1}) (dense or sparse).
        """
        if len(layers) < 1:
            raise ValueError("need at least the output layer")
        sizes = [np.asarray(b).ravel().shape[0] for _, b in layers]
        n = layers[0][0].shape[1]
        hid = sizes[:-1]
        H = int(sum(hid))
        ptr = np.concatenate([[0], np.cumsum(hid)]).astype(np.int64)
        Win = sp.lil_matrix((H, n))
        Wh = sp.lil_matrix((H, H))
        if H == 0:
            W, b = layers[0]
            return cls(n, sp.csr_matrix((0, n)), sp.csr_matrix((0, 0)), np.zeros(0),
                       sp.csr_matrix(W), sp.csr_matrix((len(b), 0)), b, np.array([0]))
        blocks_in = []
        rows_h = []
        for l, (W, b) in enumerate(layers[:-1]):
            W = sp.csr_matrix(W)
            if l == 0:
                blocks_in.append(W)
            else:
                blocks_in.append(sp.csr_matrix((W.shape[0], n)))
                # place W in rows ptr[l]:ptr[l+1], cols ptr[l-1]:ptr[l]
                rows_h.append((l, W))
        Win = sp.vstack(blocks_in).tocsr()
        Wh = sp.lil_matrix((H, H))
        for l, W in rows_h:
            Wh[ptr[l]:ptr[l + 1], ptr[l - 1]:ptr[l]] = W
        bh = np.concatenate([np.asarray(b, dtype=np.float64).ravel() for _, b in layers[:-1]])
        Wo, bo = layers[-1]
        Wout_h = sp.lil_matrix((sizes[-1], H))
        Wout_h[:, ptr[-2]:ptr[-1]] = sp.csr_matrix(Wo)
        return cls(n, Win, Wh.tocsr(), bh, sp.csr_matrix((sizes[-1], n)), Wout_h.tocsr(),
                   np.asarray(bo, dtype=np.float64).ravel(), ptr)

    @classmethod
    def from_torch(cls, modules, input_shape, sparse_tol: float = 0.0):
        """Network from a sequence of torch modules, in forward order.

        Supported: Linear, Conv2d (any stride / padding), MaxPool2d (no padding, no
        dilation, ceil_mode False), Flatten, ReLU, Dropout and Identity (Dropout is
        ignored, i.e. evaluation mode). Consecutive affine modules are composed and
        every ReLU closes a hidden layer.

        MaxPool2d is linearised exactly as in the paper (Section II): the maximum of a
        window is computed by a tournament of pairwise maxima,
            max(a, b) = R(a - b) + b,
        each round being one hidden layer of ReLU neurons R(a - b); the term + b is a
        skip connection. A 2x2 window thus costs 3 ReLU neurons in 2 layers. The
        function is unchanged (ties included), only the neuron graph is different.

        `modules` may be an nn.Sequential or any iterable of modules; for a model with
        a custom forward use `src.optim.build_polytopes_cnn.model_to_sequential`.
        `input_shape` excludes the batch dimension, e.g. (1, 28, 28) or (784,).
        """
        import copy

        import torch
        import torch.nn as nn

        flat = []
        for m_ in modules:  # unroll nested Sequentials
            flat.extend(list(m_) if isinstance(m_, nn.Sequential) else [m_])

        n = int(np.prod(input_shape))
        cur_shape = tuple(input_shape)
        # current vector v = Cin @ y + Ch @ h + cb, as a function of the input y and of
        # the outputs h of the hidden neurons created so far (Ch has H_cur columns)
        Cin = sp.identity(n, format="csr", dtype=np.float64)
        Ch = sp.csr_matrix((n, 0))
        cb = np.zeros(n)
        blocks = []          # hidden layers: (Win rows, Wh rows, bias)
        H_cur = 0

        def widen(M, ncols):
            M = sp.csr_matrix(M)
            return sp.csr_matrix((M.data, M.indices, M.indptr), shape=(M.shape[0], ncols))

        def add_layer(Rin, Rh, rb):
            """Create ReLU neurons R(Rin y + Rh h + rb); return the selection of their outputs."""
            nonlocal H_cur
            d = Rin.shape[0]
            blocks.append((sp.csr_matrix(Rin), widen(Rh, H_cur), np.asarray(rb, dtype=np.float64)))
            sel = sp.csr_matrix((np.ones(d), (np.arange(d), H_cur + np.arange(d))),
                                shape=(d, H_cur + d))
            H_cur += d
            return sel

        def affine_of(module, shape):
            """Matrix and bias of an affine torch module acting on tensors of `shape`."""
            d = int(np.prod(shape))
            with torch.no_grad():
                dt = torch.float64
                mod = module.to(dt)
                zero = torch.zeros((1, *shape), dtype=dt)
                b0 = mod(zero)
                eye = torch.eye(d, dtype=dt).reshape(d, *shape)
                out = mod(eye) - b0
            out_shape = tuple(b0.shape[1:])
            M = out.reshape(d, -1).T.numpy()
            if sparse_tol is not None:
                M = np.where(np.abs(M) > sparse_tol, M, 0.0)
            return sp.csr_matrix(M), b0.reshape(-1).numpy(), out_shape

        for m_ in flat:
            if isinstance(m_, (nn.Dropout, nn.Identity)):
                continue
            if isinstance(m_, nn.Flatten):
                cur_shape = (int(np.prod(cur_shape)),)
                continue
            if isinstance(m_, nn.ReLU):
                sel = add_layer(Cin, Ch, cb)
                Cin = sp.csr_matrix((sel.shape[0], n))
                Ch, cb = sel, np.zeros(sel.shape[0])
                continue
            if isinstance(m_, (nn.Linear, nn.Conv2d)):
                M, c, out_shape = affine_of(copy.deepcopy(m_), cur_shape)
                Cin = (M @ Cin).tocsr()
                Ch = (M @ Ch).tocsr()
                cb = M @ cb + c
                cur_shape = out_shape
                continue
            if isinstance(m_, nn.MaxPool2d):
                Cin, Ch, cb, cur_shape = cls._maxpool_tournament(
                    m_, Cin, Ch, cb, cur_shape, add_layer, widen)
                continue
            raise NotImplementedError(f"module {type(m_).__name__} is not supported")

        H = H_cur
        if H == 0:
            return cls(n, sp.csr_matrix((0, n)), sp.csr_matrix((0, 0)), np.zeros(0),
                       Cin, sp.csr_matrix((Cin.shape[0], 0)), cb, np.array([0]))
        Win = sp.vstack([B[0] for B in blocks]).tocsr()
        Wh = sp.vstack([widen(B[1], H) for B in blocks]).tocsr()
        bh = np.concatenate([B[2] for B in blocks])
        ptr = np.concatenate([[0], np.cumsum([B[0].shape[0] for B in blocks])]).astype(np.int64)
        return cls(n, Win, Wh, bh, Cin, widen(Ch, H), cb, ptr)

    @staticmethod
    def _maxpool_tournament(pool, Cin, Ch, cb, shape, add_layer, widen):
        """Linearise MaxPool2d by pairwise tournaments (helper of `from_torch`)."""
        def pair(v):
            return (v, v) if isinstance(v, int) else tuple(v)

        k, s = pair(pool.kernel_size), pair(pool.stride if pool.stride is not None
                                             else pool.kernel_size)
        if pair(pool.padding) != (0, 0) or pair(pool.dilation) != (1, 1) or pool.ceil_mode:
            raise NotImplementedError("MaxPool2d with padding, dilation or ceil_mode")
        if len(shape) == 2:
            shape = (1, *shape)
        C, Hh, Ww = shape
        Ho, Wo = (Hh - k[0]) // s[0] + 1, (Ww - k[1]) // s[1] + 1
        ch, i, j = np.meshgrid(np.arange(C), np.arange(Ho), np.arange(Wo), indexing="ij")
        ch, i, j = ch.ravel(), i.ravel(), j.ravel()      # output order (C, Ho, Wo)
        # one candidate per cell of the window: rows of the current vector
        cands = []
        for di in range(k[0]):
            for dj in range(k[1]):
                rows = ch * Hh * Ww + (i * s[0] + di) * Ww + (j * s[1] + dj)
                cands.append((Cin[rows], Ch[rows], cb[rows]))
        # tournament: each round is one hidden layer
        while len(cands) > 1:
            pairs = [(cands[2 * q], cands[2 * q + 1]) for q in range(len(cands) // 2)]
            odd = cands[-1] if len(cands) % 2 else None
            Rin = sp.vstack([a[0] - b[0] for a, b in pairs]).tocsr()
            Rh = sp.vstack([widen(a[1], max(a[1].shape[1], b[1].shape[1]))
                            - widen(b[1], max(a[1].shape[1], b[1].shape[1]))
                            for a, b in pairs]).tocsr()
            rb = np.concatenate([a[2] - b[2] for a, b in pairs])
            sel = add_layer(Rin, Rh, rb)
            Hn = sel.shape[1]
            nw = len(ch)
            new = []
            for q, (a, b) in enumerate(pairs):     # max(a, b) = R(a - b) + b
                S = sel[q * nw:(q + 1) * nw]
                new.append((b[0].copy(), widen(b[1], Hn) + S, b[2].copy()))
            if odd is not None:
                new.append((odd[0], widen(odd[1], Hn), odd[2]))
            cands = new
        Cin, Ch, cb = cands[0]
        return sp.csr_matrix(Cin), sp.csr_matrix(Ch), cb, (C, Ho, Wo)
